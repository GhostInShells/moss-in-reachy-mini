# src

## Design Rationale

Since MOSS is driven by Python, it still depends on many features and modules implemented in Python.
These features and modules can be added and refined incrementally after the prototype is distributed. Ideally they are developed and completed by AI.

In other words, a Python file is itself a form of configuration (code as configuration).
Therefore the src directory should be added to PYTHON PATH automatically when MOSS starts.

The reason modules start with the uppercase `MOSS` — a break from conventional naming — is also to avoid conflicts with other systems.
