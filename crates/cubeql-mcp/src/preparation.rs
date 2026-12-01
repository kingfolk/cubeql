//! One host-only preparation per session. Stop requests are cooperative; occupied
//! capacity is released only after the host thread exits and its output is reclaimed.
use crate::contract::ToolFailure;
use cubeql_code::retrieval::{PrebuiltTextIndex, SearchStrategy};
use cubeql_embeddings::EmbeddingConfig;
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    thread::JoinHandle,
    time::{Duration, Instant},
};

pub(crate) struct Prepared {
    pub id: String,
    pub text: PrebuiltTextIndex,
    pub preflight_ms: f64,
    pub text_index_ms: f64,
    ready_at: Instant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopReason {
    Cancelled,
    Timeout,
}
impl StopReason {
    fn name(self) -> &'static str {
        match self {
            Self::Cancelled => "cancelled",
            Self::Timeout => "timeout",
        }
    }
    fn terminal(self) -> &'static str {
        match self {
            Self::Cancelled => "cancelled",
            Self::Timeout => "timed_out",
        }
    }
    fn failure(self) -> ToolFailure {
        match self {
            Self::Cancelled => ToolFailure::new("cancelled", "preparation cancelled"),
            Self::Timeout => ToolFailure::new(
                "preparation_timeout",
                "preparation exceeded its cooperative deadline",
            ),
        }
    }
}
#[derive(Clone, Copy)]
struct StopRequest {
    reason: StopReason,
    at: Instant,
}
struct StopSignal {
    deadline: Instant,
    requested: Mutex<Option<StopRequest>>,
}
impl StopSignal {
    fn requested(&self) -> Option<StopRequest> {
        *self.requested.lock().unwrap()
    }
    fn request(&self, reason: StopReason, now: Instant) {
        // Only small metadata is protected; no IO, parsing, joining or callbacks under lock.
        let mut requested = self.requested.lock().unwrap();
        if requested.is_none() {
            *requested = Some(StopRequest { reason, at: now });
        }
    }
    fn checkpoint(&self, now: Instant) -> Result<(), ToolFailure> {
        if now >= self.deadline {
            self.request(StopReason::Timeout, now);
        }
        match self.requested() {
            Some(stop) => Err(stop.reason.failure()),
            None => Ok(()),
        }
    }
}
struct Completed {
    at: Instant,
    result: Result<Prepared, ToolFailure>,
}

pub(crate) struct Preparation {
    pub token: String,
    pub baseline: String,
    state: &'static str,
    signal: Arc<StopSignal>,
    task: Option<JoinHandle<Completed>>,
    candidate: Option<Prepared>,
    candidate_id: Option<String>,
    error: Option<ToolFailure>,
    ready_ttl: Duration,
    ready_at: Option<Instant>,
    started_at: Instant,
    finished_at: Option<Instant>,
    timeout: Duration,
    timings: Option<(f64, f64)>,
}
impl Preparation {
    pub fn start(
        token: String,
        baseline: String,
        path: PathBuf,
        config: Option<EmbeddingConfig>,
        ready_ttl: Duration,
        timeout: Duration,
    ) -> Result<Self, ToolFailure> {
        Self::spawn(token, baseline, ready_ttl, timeout, move |signal| {
            Self::load(path, config, signal)
        })
    }
    fn load(
        path: PathBuf,
        config: Option<EmbeddingConfig>,
        signal: &StopSignal,
    ) -> Result<Prepared, ToolFailure> {
        signal.checkpoint(Instant::now())?;
        let start = Instant::now();
        let candidate = crate::snapshot::load_candidate(
            &path,
            config.as_ref(),
            crate::snapshot::MAX_RELOAD_BYTES,
        )?;
        let preflight_ms = start.elapsed().as_secs_f64() * 1000.0;
        signal.checkpoint(Instant::now())?;
        let start = Instant::now();
        let text = PrebuiltTextIndex::new(candidate.code);
        text.warm_up(SearchStrategy::Hybrid);
        Ok(Prepared {
            id: candidate.snapshot_id,
            text,
            preflight_ms,
            text_index_ms: start.elapsed().as_secs_f64() * 1000.0,
            ready_at: Instant::now(),
        })
    }

    #[cfg(test)]
    pub(crate) fn start_after_gate(
        token: String,
        baseline: String,
        path: PathBuf,
        config: Option<EmbeddingConfig>,
        ready_ttl: Duration,
        timeout: Duration,
        gate: std::sync::mpsc::Receiver<()>,
    ) -> Result<Self, ToolFailure> {
        Self::spawn(token, baseline, ready_ttl, timeout, move |signal| {
            // Simulate one non-preemptible host phase. This hook is not compiled into the binary.
            gate.recv()
                .map_err(|_| ToolFailure::new("test_gate", "test controller disconnected"))?;
            Self::load(path, config, signal)
        })
    }
    fn spawn(
        token: String,
        baseline: String,
        ready_ttl: Duration,
        timeout: Duration,
        prepare: impl FnOnce(&StopSignal) -> Result<Prepared, ToolFailure> + Send + 'static,
    ) -> Result<Self, ToolFailure> {
        let started_at = Instant::now();
        let deadline = started_at
            .checked_add(timeout)
            .ok_or_else(|| ToolFailure::invalid("preparation timeout overflows monotonic clock"))?;
        let signal = Arc::new(StopSignal {
            deadline,
            requested: Mutex::new(None),
        });
        let flag = signal.clone();
        let task = std::thread::Builder::new()
            .name("cubeql-snapshot-prepare".into())
            .spawn(move || {
                let result = prepare(&flag);
                let at = Instant::now();
                // Enforce the final boundary even when the loader returned an error. A stop
                // request always wins over a late success; output is dropped on this host thread.
                let result = flag.checkpoint(at).and(result).map(|mut candidate| {
                    candidate.ready_at = at;
                    candidate
                });
                Completed { at, result }
            })
            .map_err(|error| ToolFailure::new("prepare_failed", error.to_string()))?;
        Ok(Self {
            token,
            baseline,
            state: "preparing",
            signal,
            task: Some(task),
            candidate: None,
            candidate_id: None,
            error: None,
            ready_ttl,
            ready_at: None,
            started_at,
            finished_at: None,
            timeout,
            timings: None,
        })
    }
    pub fn poll(&mut self) {
        self.poll_at(Instant::now());
    }
    fn poll_at(&mut self, now: Instant) {
        if self.task.as_ref().is_some_and(|task| task.is_finished()) {
            let completed = self
                .task
                .take()
                .unwrap()
                .join()
                .unwrap_or_else(|_| Completed {
                    at: now,
                    result: Err(ToolFailure::new(
                        "prepare_failed",
                        "preparation thread panicked",
                    )),
                });
            if let Some(stop) = self.signal.requested() {
                self.state = stop.reason.terminal();
                self.finished_at = Some(now);
                // Drop any completed output before advertising that capacity is free.
                drop(completed.result);
            } else {
                match completed.result {
                    Ok(candidate) => {
                        self.ready_at = Some(candidate.ready_at);
                        self.timings = Some((candidate.preflight_ms, candidate.text_index_ms));
                        self.candidate_id = Some(candidate.id.clone());
                        self.candidate = Some(candidate);
                        self.state = "ready";
                    }
                    Err(error) => {
                        self.error = Some(error);
                        self.state = "failed";
                        self.finished_at = Some(completed.at);
                    }
                }
            }
        } else if self.task.is_some() {
            let _ = self.signal.checkpoint(now);
            if self.signal.requested().is_some() {
                self.state = "cancelling";
            }
        }
        if self.candidate.is_some()
            && self
                .ready_at
                .is_some_and(|ready| now.saturating_duration_since(ready) >= self.ready_ttl)
        {
            self.candidate = None;
            self.state = "expired";
            self.finished_at = Some(now);
            eprintln!(
                "{}",
                json!({"format_version":1,"event":"preparation_expired", "preparation_id":self.token,
                "candidate_snapshot_id":self.candidate_id,"ready_ttl_ms":self.ready_ttl.as_secs_f64()*1000.0})
            );
        }
    }
    pub fn occupied(&self) -> bool {
        self.task.is_some() || self.candidate.is_some()
    }
    pub fn check(&self, token: &str) -> Result<(), ToolFailure> {
        if self.token != token {
            return Err(ToolFailure::new(
                "unknown_preparation",
                "unknown or replaced preparation_id",
            ));
        }
        Ok(())
    }
    pub fn status(&self, active: &str) -> Value {
        let stop = self.signal.requested();
        json!({"format_version":1,"source":"snapshot_preparation","preparation_id":self.token,
            "expected_snapshot_id":self.baseline,"active_snapshot_id":active,"state":self.state,
            "candidate_snapshot_id":self.candidate_id,"failure":self.error,
            "ready_ttl_ms":self.ready_ttl.as_secs_f64()*1000.0,
            "preparation_timeout_ms":self.timeout.as_secs_f64()*1000.0,
            "elapsed_ms":self.finished_at.unwrap_or_else(Instant::now).saturating_duration_since(self.started_at).as_secs_f64()*1000.0,
            "preparation_ms":self.ready_at.map(|ready| ready.saturating_duration_since(self.started_at).as_secs_f64()*1000.0),
            "stop_reason":stop.map(|request| request.reason.name()),
            "stop_requested_ms":stop.map(|request| request.at.saturating_duration_since(self.started_at).as_secs_f64()*1000.0),
            "capacity_occupied":self.occupied(),"host_task_pending":self.task.is_some(),
            "candidate_retained":self.candidate.is_some(),
            "preflight_ms":self.timings.map(|timings| timings.0),
            "text_index_ms":self.timings.map(|timings| timings.1)})
    }
    pub fn cancel(&mut self) -> Result<(), ToolFailure> {
        self.poll();
        if self.state == "committed" {
            return Err(ToolFailure::new(
                "already_committed",
                "committed preparation cannot be cancelled",
            ));
        }
        if !self.occupied() {
            return Ok(());
        } // Keep expired/failed/timeout reasons and elapsed time stable.
        let now = Instant::now();
        if self.task.is_some() {
            let _ = self.signal.checkpoint(now);
        }
        self.signal.request(StopReason::Cancelled, now);
        self.candidate = None;
        if self.task.is_some() {
            self.state = "cancelling";
        } else {
            self.state = "cancelled";
            self.finished_at = Some(now);
        }
        Ok(())
    }
    pub fn take(&mut self, active: &str, expected: &str) -> Result<Prepared, ToolFailure> {
        self.poll();
        if active != expected {
            return Err(ToolFailure::new(
                "snapshot_mismatch",
                "supplied snapshot identity is not active",
            ));
        }
        if active != self.baseline {
            if self.task.is_none() && self.candidate.is_some() {
                self.candidate = None;
                self.state = "stale";
                self.finished_at = Some(Instant::now());
            }
            return Err(ToolFailure::new(
                "snapshot_mismatch",
                "active snapshot differs from preparation baseline",
            ));
        }
        if self.state == "expired" {
            return Err(ToolFailure::new(
                "preparation_expired",
                "prepared candidate expired; start a new preparation",
            ));
        }
        if self.state == "timed_out" {
            return Err(StopReason::Timeout.failure());
        }
        self.candidate.take().ok_or_else(|| {
            ToolFailure::new(
                "preparation_not_ready",
                "preparation is not ready to commit",
            )
        })
    }
    pub fn finish(&mut self, error: Option<ToolFailure>) {
        self.state = if error.is_some() {
            "failed"
        } else {
            "committed"
        };
        self.error = error;
        self.finished_at = Some(Instant::now());
    }
}
impl Drop for Preparation {
    fn drop(&mut self) {
        // Never join a running parser during shutdown. At most one detached host task
        // remains until its next stop boundary or process exit; it owns no model/device.
        if self.task.is_some() {
            self.signal.request(StopReason::Cancelled, Instant::now());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubeql_code::{BuildOptions, build_repository_with_provider};
    use cubeql_embeddings::{EmbeddingProvider, HashProvider};
    use std::sync::mpsc;

    fn ready_candidate(ready_at: Instant) -> (Prepared, std::sync::Weak<cubeql_code::CodeIndex>) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("lib.rs"), "pub fn alpha() {}\n").unwrap();
        let mut provider = HashProvider::new(16).unwrap();
        let code = build_repository_with_provider(
            dir.path(),
            &BuildOptions::for_embedding(provider.config()).unwrap(),
            None,
            &mut provider,
            2,
        )
        .unwrap()
        .index;
        let text = PrebuiltTextIndex::new(code);
        text.warm_up(SearchStrategy::Hybrid);
        let weak = Arc::downgrade(&text.shared_code());
        (
            Prepared {
                id: "candidate".into(),
                text,
                preflight_ms: 1.0,
                text_index_ms: 2.0,
                ready_at,
            },
            weak,
        )
    }
    fn retained(candidate: Prepared, ttl: Duration) -> Preparation {
        let started_at = candidate.ready_at;
        Preparation {
            token: "prepare:1".into(),
            baseline: "active".into(),
            state: "ready",
            signal: Arc::new(StopSignal {
                deadline: started_at + Duration::from_secs(3600),
                requested: Mutex::new(None),
            }),
            task: None,
            ready_at: Some(candidate.ready_at),
            timings: Some((candidate.preflight_ms, candidate.text_index_ms)),
            candidate_id: Some(candidate.id.clone()),
            candidate: Some(candidate),
            error: None,
            ready_ttl: ttl,
            started_at,
            finished_at: None,
            timeout: Duration::from_secs(3600),
        }
    }
    fn wait_finished(p: &mut Preparation) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while p.task.as_ref().is_some_and(|task| !task.is_finished()) {
            assert!(Instant::now() < deadline, "test task did not exit");
            std::thread::yield_now();
        }
        p.poll();
    }
    fn gated() -> (
        Preparation,
        mpsc::Sender<()>,
        std::sync::Weak<cubeql_code::CodeIndex>,
    ) {
        let (candidate, weak) = ready_candidate(Instant::now());
        let (release, gate) = mpsc::channel();
        let p = Preparation::spawn(
            "prepare:1".into(),
            "active".into(),
            Duration::from_secs(300),
            Duration::from_secs(3600),
            move |_| {
                gate.recv().unwrap();
                Ok(candidate)
            },
        )
        .unwrap();
        (p, release, weak)
    }

    #[test]
    fn expiry_releases_candidate_at_boundary_without_touching_active_identity() {
        let now = Instant::now();
        let (candidate, weak) = ready_candidate(now);
        let mut p = retained(candidate, Duration::from_secs(10));
        p.poll_at(now + Duration::from_secs(9));
        assert!(p.occupied());
        assert!(weak.upgrade().is_some());
        p.poll_at(now + Duration::from_secs(10));
        assert!(!p.occupied());
        assert!(weak.upgrade().is_none());
        assert_eq!(p.status("active")["active_snapshot_id"], "active");
        assert_eq!(p.status("active")["state"], "expired");
        assert_eq!(
            p.take("active", "active").err().unwrap().code,
            "preparation_expired"
        );
        p.cancel().unwrap();
        assert_eq!(p.state, "expired");
        assert_eq!(p.status("active")["text_index_ms"], 2.0);
    }
    #[test]
    fn delayed_first_poll_does_not_extend_retention_or_timeout_completed_preparation() {
        let (mut p, release, weak) = gated();
        release.send(()).unwrap();
        while !p.task.as_ref().unwrap().is_finished() {
            std::thread::yield_now();
        }
        p.poll_at(p.started_at + Duration::from_secs(4000));
        assert_eq!(p.state, "expired");
        assert!(p.signal.requested().is_none());
        assert!(!p.occupied());
        assert!(weak.upgrade().is_none());
    }
    #[test]
    fn taken_candidate_does_not_expire_during_explicit_commit_and_timings_are_retained() {
        let (candidate, _weak) = ready_candidate(Instant::now());
        let mut p = retained(candidate, Duration::from_secs(10));
        let prepared = p.take("active", "active").unwrap();
        p.finish(None);
        let status = p.status("active");
        p.poll_at(Instant::now() + Duration::from_secs(20));
        assert_eq!(p.state, "committed");
        assert_eq!(prepared.id, "candidate");
        assert_eq!(status, p.status("active"));
        assert_eq!(status["preflight_ms"], 1.0);
    }
    #[test]
    fn timeout_requests_stop_at_boundary_but_keeps_capacity_until_thread_exit() {
        let (mut p, release, weak) = gated();
        p.poll_at(p.signal.deadline - Duration::from_nanos(1));
        assert_eq!(p.state, "preparing");
        p.poll_at(p.signal.deadline);
        let status = p.status("active");
        assert_eq!(status["state"], "cancelling");
        assert_eq!(status["stop_reason"], "timeout");
        assert_eq!(status["capacity_occupied"], true);
        assert_eq!(status["host_task_pending"], true);
        assert!(weak.upgrade().is_some());
        p.cancel().unwrap();
        assert_eq!(p.signal.requested().unwrap().reason, StopReason::Timeout);
        release.send(()).unwrap();
        wait_finished(&mut p);
        assert_eq!(p.state, "timed_out");
        assert!(!p.occupied());
        assert!(weak.upgrade().is_none());
        assert_eq!(
            p.take("active", "active").err().unwrap().code,
            "preparation_timeout"
        );
        let status = p.status("active");
        p.cancel().unwrap();
        assert_eq!(status, p.status("active"));
    }
    #[test]
    fn manual_stop_reason_is_not_overwritten_by_later_timeout() {
        let (mut p, release, weak) = gated();
        p.cancel().unwrap();
        let requested = p.status("active")["stop_requested_ms"].clone();
        p.poll_at(p.signal.deadline + Duration::from_secs(1));
        assert_eq!(p.status("active")["stop_reason"], "cancelled");
        assert_eq!(p.status("active")["stop_requested_ms"], requested);
        assert!(p.occupied());
        release.send(()).unwrap();
        wait_finished(&mut p);
        assert_eq!(p.state, "cancelled");
        assert!(!p.occupied());
        assert!(weak.upgrade().is_none());
    }
    #[test]
    fn late_loader_error_is_overridden_by_cooperative_timeout() {
        let (release, gate) = mpsc::channel();
        let mut p = Preparation::spawn(
            "prepare:1".into(),
            "active".into(),
            Duration::from_secs(300),
            Duration::from_secs(3600),
            move |_| {
                gate.recv().unwrap();
                Err(ToolFailure::new("reload_failed", "late IO failure"))
            },
        )
        .unwrap();
        p.poll_at(p.signal.deadline);
        release.send(()).unwrap();
        wait_finished(&mut p);
        assert_eq!(p.state, "timed_out");
        assert_eq!(
            p.take("active", "active").err().unwrap().code,
            "preparation_timeout"
        );
        assert!(!p.occupied());
    }
    #[test]
    fn host_panic_fails_closed_and_reports_free_capacity() {
        let mut p = Preparation::spawn(
            "prepare:1".into(),
            "active".into(),
            Duration::from_secs(300),
            Duration::from_secs(3600),
            |_| panic!("test panic"),
        )
        .unwrap();
        wait_finished(&mut p);
        assert_eq!(p.state, "failed");
        assert!(!p.occupied());
        assert_eq!(p.error.as_ref().unwrap().code, "prepare_failed");
        assert_eq!(p.status("active")["preflight_ms"], Value::Null);
    }
    #[test]
    fn ready_cancellation_after_preparation_deadline_is_manual_not_timeout() {
        let (candidate, weak) = ready_candidate(Instant::now());
        let mut p = retained(candidate, Duration::from_secs(300));
        p.signal = Arc::new(StopSignal {
            deadline: Instant::now() - Duration::from_secs(1),
            requested: Mutex::new(None),
        });
        p.cancel().unwrap();
        assert_eq!(p.state, "cancelled");
        assert_eq!(p.status("active")["stop_reason"], "cancelled");
        assert!(weak.upgrade().is_none());
    }
}
