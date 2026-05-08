//! GPU-batch FLUX constraint VM.
//!
//! Evaluates N constraint programs simultaneously using the FLUX ISA.
//! Each program gets its own stack and program counter. The GPU kernel
//! runs one thread per program — zero cross-thread synchronization.

pub mod vm;
pub mod opcodes;
pub mod batch;

pub use vm::*;
pub use opcodes::*;
pub use batch::*;
