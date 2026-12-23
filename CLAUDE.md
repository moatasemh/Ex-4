# Project Rules for AI Assistants (KISS & No Vibe Coding)

Before writing any code, read `README.md`, `docs/SRS.md`, and `docs/simulator_review.md`.

## Hard Rules
1. **Strict Separation of Concerns:** Never mix code across `src/hardware/`, `src/perception/`, `src/control/`, `src/sim/`, and `src/recording/`. Only modify files explicitly requested in the current task.
2. **Externalized Config:** Put ALL tunable numbers (HSV thresholds, ROI crop, PD gains, speeds, trim, latency, deadband) in `config/params.yaml`. Never hardcode magic numbers in Python files.
3. **KISS Only:** CPU-only Python (`opencv-python`, `numpy`, `pyyaml`). No deep learning, no heavy 3D engines, no over-engineered abstractions. Keep every module small, readable, and runnable by a non-CS student.
4. **One Small Step at a Time:** Implement only the single milestone requested. Do not refactor unrelated modules or proactively build future steps.
5. **Measurable Verification:** Every task must end with a single concrete command I can run to verify it works before committing.
6. **Do Not Touch Reference File:** Keep `beginner_car_control.py` untouched as a hardware sanity-check reference.