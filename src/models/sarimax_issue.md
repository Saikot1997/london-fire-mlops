
### The Actual Issue
SARIMAX's model initialization and fitting process is incompatible with Airflow's task execution environment. Specifically, SARIMAX hangs when running directly in an Airflow worker process, but works fine in a fresh subprocess or local execution.

1. **Misidentified the problem scope** - I initially assumed it was a code issue (paths, imports, parameters) when it was actually an environment/process management conflict.

2. **Identical environments masked the issue** - Both local and DAG had the same Python packages, BLAS libraries, and configurations, which eliminated the obvious culprits but made the real issue harder to identify.

3. **The hang occurred before any visible output** - SARIMAX was hanging during model initialization (before fit() iterations), making it hard to pinpoint where exactly it failed.

4. **Multiple red herrings**:
   - Spent time on path issues when imports were working fine
   - Tried simplifying SARIMAX parameters when complexity wasn't the issue
   - Attempted various optimization methods when the optimizer never even started

### The Solution
Run SARIMAX in an isolated subprocess within the DAG task. This bypasses whatever process-level state or resource management in Airflow conflicts with SARIMAX's initialization routines.

### Key Lessons
1. When identical code works locally but fails in orchestration, it's likely a process/environment conflict, not a code bug
2. Scientific computing libraries (especially those with complex C/Fortran backends like SARIMAX) can have subtle incompatibilities with task orchestration frameworks
3. Subprocess isolation is a valid workaround when debugging time exceeds development time
4. Sometimes the "hacky" solution (subprocess) is the right solution when the alternative is endless debugging of third-party library internals

The core issue appears to be that Airflow's worker process has some state or configuration that interferes with how SARIMAX initializes its internal matrices or optimization routines, possibly related to threading or memory management in the statsmodels C extensions.