//! One host-only background preparation per session. All state transitions are owned by
//! the retrieval worker; model/device objects never leave that thread.
use crate::contract::ToolFailure;
use cubeql_code::retrieval::{PrebuiltTextIndex, SearchStrategy};
use cubeql_embeddings::EmbeddingConfig;
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::Instant,
};

pub(crate) struct Prepared {
    pub id: String,
    pub text: PrebuiltTextIndex,
    pub preflight_ms: f64,
    pub text_index_ms: f64,
}

pub(crate) struct Preparation {
    pub token: String,
    pub baseline: String,
    state: &'static str,
    cancel: Arc<AtomicBool>,
    task: Option<JoinHandle<Result<Prepared, ToolFailure>>>,
    candidate: Option<Prepared>,
    candidate_id: Option<String>,
    error: Option<ToolFailure>,
}
impl Preparation {
    pub fn start(
        token: String,
        baseline: String,
        path: PathBuf,
        config: Option<EmbeddingConfig>,
    ) -> Result<Self, ToolFailure> {
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let task = std::thread::Builder::new()
            .name("cubeql-snapshot-prepare".into())
            .spawn(move || {
                let cancelled = || {
                    if flag.load(Ordering::Acquire) {
                        Err(ToolFailure::new("cancelled", "preparation cancelled"))
                    } else {
                        Ok(())
                    }
                };
                cancelled()?;
                let start = Instant::now();
                let candidate = crate::snapshot::load_candidate(
                    &path,
                    config.as_ref(),
                    crate::snapshot::MAX_RELOAD_BYTES,
                )?;
                let preflight_ms = start.elapsed().as_secs_f64() * 1000.0;
                cancelled()?;
                let start = Instant::now();
                let text = PrebuiltTextIndex::new(candidate.code);
                text.warm_up(SearchStrategy::Hybrid);
                let text_index_ms = start.elapsed().as_secs_f64() * 1000.0;
                cancelled()?;
                Ok(Prepared {
                    id: candidate.snapshot_id,
                    text,
                    preflight_ms,
                    text_index_ms,
                })
            })
            .map_err(|e| ToolFailure::new("prepare_failed", e.to_string()))?;
        Ok(Self {
            token,
            baseline,
            state: "preparing",
            cancel,
            task: Some(task),
            candidate: None,
            candidate_id: None,
            error: None,
        })
    }
    pub fn poll(&mut self) {
        if !self.task.as_ref().is_some_and(|task| task.is_finished()) {
            return;
        }
        let result = self.task.take().unwrap().join().unwrap_or_else(|_| {
            Err(ToolFailure::new(
                "prepare_failed",
                "preparation thread panicked",
            ))
        });
        if self.cancel.load(Ordering::Acquire) {
            self.state = "cancelled";
            return;
        }
        match result {
            Ok(candidate) => {
                self.candidate_id = Some(candidate.id.clone());
                self.candidate = Some(candidate);
                self.state = "ready";
            }
            Err(error) => {
                self.error = Some(error);
                self.state = "failed";
            }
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
        json!({"format_version":1,"source":"snapshot_preparation","preparation_id":self.token,
            "expected_snapshot_id":self.baseline,"active_snapshot_id":active,"state":self.state,
            "candidate_snapshot_id":self.candidate_id,"failure":self.error,
            "preflight_ms":self.candidate.as_ref().map(|c| c.preflight_ms),
            "text_index_ms":self.candidate.as_ref().map(|c| c.text_index_ms)})
    }
    pub fn cancel(&mut self) -> Result<(), ToolFailure> {
        if self.state == "committed" {
            return Err(ToolFailure::new(
                "already_committed",
                "committed preparation cannot be cancelled",
            ));
        }
        self.cancel.store(true, Ordering::Release);
        self.candidate = None;
        if self.task.is_some() {
            self.state = "cancelling";
        } else if self.state == "ready" {
            self.state = "cancelled";
        }
        Ok(())
    }
    pub fn take(&mut self, active: &str, expected: &str) -> Result<Prepared, ToolFailure> {
        if active != expected {
            return Err(ToolFailure::new(
                "snapshot_mismatch",
                "supplied snapshot identity is not active",
            ));
        }
        if active != self.baseline {
            // Do not interrupt an in-progress job. It remains bounded and can be cancelled.
            if self.task.is_none() && self.candidate.is_some() {
                self.candidate = None;
                self.state = "stale";
            }
            return Err(ToolFailure::new(
                "snapshot_mismatch",
                "active snapshot differs from preparation baseline",
            ));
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
    }
}
impl Drop for Preparation {
    fn drop(&mut self) {
        // Shutdown never waits indefinitely for parsing. At most one detached host task can
        // remain until its next cancellation boundary or process exit; it owns no model.
        self.cancel.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn cancellation_retains_capacity_until_running_thread_exits_and_panics_fail_closed() {
        let (release, gate) = mpsc::channel();
        let task = std::thread::spawn(move || {
            gate.recv().unwrap();
            Err(ToolFailure::new("test", "phase finished"))
        });
        let mut p = Preparation {
            token: "prepare:1".into(),
            baseline: "old".into(),
            state: "preparing",
            cancel: Arc::new(AtomicBool::new(false)),
            task: Some(task),
            candidate: None,
            candidate_id: None,
            error: None,
        };
        p.cancel().unwrap();
        p.poll();
        assert!(p.occupied());
        assert_eq!(p.state, "cancelling");
        assert!(p.take("old", "old").is_err());
        release.send(()).unwrap();
        while !p.task.as_ref().unwrap().is_finished() {
            std::thread::yield_now();
        }
        p.poll();
        assert!(!p.occupied());
        assert_eq!(p.state, "cancelled");
        p.cancel = Arc::new(AtomicBool::new(false));
        p.task = Some(std::thread::spawn(|| panic!("test panic")));
        while !p.task.as_ref().unwrap().is_finished() {
            std::thread::yield_now();
        }
        p.poll();
        assert_eq!(p.state, "failed");
        assert_eq!(p.error.as_ref().unwrap().code, "prepare_failed");
    }
}
