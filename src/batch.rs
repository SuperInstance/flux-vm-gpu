//! Batch FLUX VM — run N programs in parallel.
//!
//! This is the CPU simulation of what the CUDA kernel does:
//! N independent FLUX VMs running in parallel via rayon.

use crate::vm::FluxVM;
use rayon::prelude::*;

/// Result of a batch FLUX VM evaluation.
#[derive(Debug, Clone)]
pub struct BatchResult {
    /// Error mask from each program
    pub error_masks: Vec<u32>,
    /// Top-of-stack from each program
    pub results: Vec<i64>,
    /// Cycle counts per program
    pub cycles: Vec<u32>,
    /// Max cycles (WCET across batch)
    pub wcet: u32,
    /// Total constraint violations (any error bit set)
    pub violations: usize,
}

/// Run a batch of FLUX programs in parallel.
pub fn eval_batch(programs: Vec<FluxVM>, max_cycles: u32) -> BatchResult {
    let results: Vec<(u32, i64, u32)> = programs.into_par_iter()
        .map(|mut vm| {
            vm.run(max_cycles);
            (vm.error_mask(), vm.tos(), vm.cycles)
        })
        .collect();

    let wcet = results.iter().map(|r| r.2).max().unwrap_or(0);
    let violations = results.iter().filter(|r| r.0 != 0).count();

    BatchResult {
        error_masks: results.iter().map(|r| r.0).collect(),
        results: results.iter().map(|r| r.1).collect(),
        cycles: results.iter().map(|r| r.2).collect(),
        wcet,
        violations,
    }
}

/// Run the same program N times with different sensor readings.
/// This simulates evaluating one constraint system across many vessel states.
pub fn eval_replicated(program: Vec<u8>, sensor_batches: Vec<[i64; 12]>, max_cycles: u32) -> BatchResult {
    let vms: Vec<FluxVM> = sensor_batches.into_iter().map(|sensors| {
        let mut vm = FluxVM::new(program.clone());
        vm.load_sensors(&sensors);
        vm
    }).collect();

    eval_batch(vms, max_cycles)
}

impl BatchResult {
    pub fn summary(&self) -> String {
        let n = self.error_masks.len();
        format!(
            "Batch: {} programs, {} violations, WCET {} cycles",
            n, self.violations, self.wcet
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opcodes::*;

    fn constraint_program() -> Vec<u8> {
        // Read sensor 0, check if in [0, 100]
        vec![
            SENSOR_READ, 0,
            PUSH, 0, 0, 0, 0,    // lo
            PUSH, 100, 0, 0, 0,  // hi
            SAT8_CHECK_M,
            HALT,
        ]
    }

    #[test]
    fn test_batch_eval() {
        let mut vms = Vec::new();
        // 10 programs, all passing
        for _ in 0..10 {
            let mut vm = FluxVM::new(constraint_program());
            vm.load_sensors(&[50, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            vms.push(vm);
        }
        let result = eval_batch(vms, 100);
        assert_eq!(result.violations, 0);
        assert_eq!(result.error_masks.len(), 10);
    }

    #[test]
    fn test_batch_with_violations() {
        let mut vms = Vec::new();
        // 5 passing, 5 failing
        for i in 0..10 {
            let mut vm = FluxVM::new(constraint_program());
            let val = if i < 5 { 50 } else { 200 }; // 200 > 100 = violation
            vm.load_sensors(&[val, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            vms.push(vm);
        }
        let result = eval_batch(vms, 100);
        assert_eq!(result.violations, 5);
    }

    #[test]
    fn test_replicated_eval() {
        let mut sensors = Vec::new();
        for i in 0..100 {
            let mut s = [0i64; 12];
            s[0] = i; // sensor 0 = 0..99
            sensors.push(s);
        }
        let result = eval_replicated(constraint_program(), sensors, 100);
        assert_eq!(result.error_masks.len(), 100);
        // All values 0-99 are in [0, 100], so no violations
        assert_eq!(result.violations, 0);
    }

    #[test]
    fn test_eis_batch() {
        // Eisenstein disk check batch: check 100 points against center (0,0)
        let eis_program = vec![
            SENSOR_READ, 0,        // pa
            SENSOR_READ, 1,        // pb
            PUSH, 0, 0, 0, 0,     // ca = 0
            PUSH, 0, 0, 0, 0,     // cb = 0
            PUSH, 4, 0, 0, 0,     // r² = 4
            EIS_IN_DISK,
            HALT,
        ];

        let mut sensors = Vec::new();
        // Points with norm ≤ 4: (0,0), (1,0), (0,1), (1,1), (-1,0), (2,0)
        let inside_points: [(i64, i64); 6] = [(0,0), (1,0), (0,1), (1,1), (-1,0), (2,0)];
        for (a, b) in &inside_points {
            let mut s = [0i64; 12];
            s[0] = *a;
            s[1] = *b;
            sensors.push(s);
        }
        // Points with norm > 4: (3,0) → norm 9
        let mut s = [0i64; 12]; s[0] = 3; s[1] = 0;
        sensors.push(s);

        let result = eval_replicated(eis_program, sensors, 100);
        // 6 inside, 1 outside
        assert_eq!(result.results.len(), 7);
        assert!(result.results[..6].iter().all(|&r| r == 1)); // inside
        assert_eq!(result.results[6], 0); // outside
    }

    #[test]
    fn test_wcet() {
        let program = vec![
            PUSH, 1, 0, 0, 0,
            PUSH, 2, 0, 0, 0,
            ADD,
            HALT,
        ];
        let vms: Vec<FluxVM> = (0..100).map(|_| FluxVM::new(program.clone())).collect();
        let result = eval_batch(vms, 100);
        assert!(result.wcet > 0);
        assert!(result.wcet <= 10);
    }
}
