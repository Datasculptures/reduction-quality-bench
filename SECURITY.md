# Security Policy

## Design Principles

RQB is designed with the following security principles, in priority order:

1. **No network access.** The tool makes zero network calls during any operation —
   no telemetry, no update checks, no remote resources of any kind. All processing
   is local.

2. **Input validation.** All user-supplied inputs are validated before use:
   - File paths are checked for null bytes and existence.
   - Files are checked for reasonable size (default 500 MB) before loading.
   - Arrays are validated for shape, data type, and finite values (NaN and Inf rejected).
   - NumPy `.npy` files are loaded with `allow_pickle=False` to prevent arbitrary code
     execution.
   - CSV/TSV files are parsed with `numpy.loadtxt`, which does not evaluate code.

3. **Output safety.** HTML reports contain no JavaScript. All output is written only
   to the user-specified output directory; the tool will not write files to any other
   location.

4. **Minimal dependencies.** Only five direct dependencies: NumPy, SciPy, scikit-learn,
   Matplotlib, and Jinja2. All are pinned to specific version ranges in `pyproject.toml`.
   No compiled extensions are authored by this project.

5. **Least privilege.** The tool does not require elevated permissions, does not
   modify system state, and does not persist any data beyond the output files.

---

## Security Audit Checklist (v0.1.0)

Completed against source at commit for version 0.1.0.

- [x] **All input paths validated.**
  `src/rqb/validation.py`: `validate_input_path()` checks for null bytes, existence,
  and file type. `validate_output_dir()` checks writability.

- [x] **No network calls anywhere in codebase.**
  Verified by grep: no imports of `requests`, `urllib`, `http.client`, `socket`,
  `ftplib`, `smtplib`, `xmlrpc`, or `ssl` in `src/`. No network calls in any module.

- [x] **No `eval()`, `exec()`, or `pickle.load()` with untrusted data.**
  Verified by grep: none found. NumPy array loading uses `np.load(..., allow_pickle=False)`.

- [x] **CSV parsing uses safe defaults only.**
  CSV/TSV files are parsed with `numpy.loadtxt(..., dtype=np.float64)`. No code
  execution path; malformed input raises `ValueError`.

- [x] **HTML output contains no executable JavaScript.**
  Verified by grep: no `<script` or `javascript:` in `src/rqb/report.py` templates.
  Jinja2 autoescape is enabled (`autoescape=True`) for all template rendering.

- [x] **All dependencies pinned and reviewed.**
  Version bounds are specified in `pyproject.toml`. All five dependencies
  (NumPy, SciPy, scikit-learn, Matplotlib, Jinja2) are well-established, widely
  audited packages with long security track records.

- [x] **No sensitive information in error messages.**
  `ValidationError` messages report the type of problem (e.g., "file not found",
  "array has NaN values") without including full system paths or internal stack details
  in the CLI output.

- [x] **Output files written only to user-specified directory.**
  In `src/rqb/api.py`: `report()` resolves the output directory with `Path.resolve()`
  and constructs all output paths within it. No path traversal is possible through
  the timestamp-based filename pattern.

---

## Reporting a Security Issue

If you discover a security vulnerability, please open a GitHub issue with the label
`security`. For sensitive issues, describe the class of vulnerability without including
a working exploit in the public issue; include reproduction steps in a private follow-up
if needed.
