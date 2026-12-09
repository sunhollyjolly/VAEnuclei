# Source provenance and validation

## Source snapshot

- Source: `PSI:~/Desktop/PSI/VAEnuclei` over the existing SSH connection.
- Preparation date: 2026-12-09.
- Previous GitHub revision: `8c4cfebd7e4e7034ee905b40f7a94b3dd2f83a72`.
- Imported: 69 source/configuration files, including 56 notebooks.
- The older Mac Desktop copy was inspected but was not used for this upload.

The synchronized Python files, ImageJ macros, shell script, and original Conda environment export retain their PSI contents. All 56 PSI notebooks retain their original cell types and source text. Only saved outputs, execution counts, and transient metadata were cleared; deterministic cell IDs were added where needed for notebook validation. The generated [manifest](source-manifest.json) records original file hashes, exported file hashes, and notebook-source hashes.

Existing GitHub files absent from the PSI source snapshot were retained, including 10 notebooks. Their saved outputs were also cleared while preserving cell sources. The [notebook directory](notebooks.md) identifies these retained notebooks. Tracked Python bytecode and macOS metadata were removed from the current tree; prior Git history remains intact.

## Included and excluded

This synchronization includes source code, configuration notebooks, analysis notebooks, the existing environment export, and the megakaryocyte progress script. New documentation, a small example runner, dependency notes, and Git ignore rules were added separately.

The approximately 1.3 TB PSI project also contains raw microscopy data and generated results. Those data, generated CSV/NumPy arrays, checkpoints, caches, and notebook output images were not copied from PSI. A small table already tracked on GitHub is retained with the existing files. This is a source repository, not a backup of the full PSI dataset.

No scientific algorithm, QC threshold, model architecture, or notebook code was changed as part of presentation cleanup. Source-code changes relative to the previous GitHub revision come from the PSI snapshot.

## Validation performed

- Original/exported SHA-256 checks for every imported file; notebook source hashes verified independently of cleared output.
- Python syntax parsing, notebook JSON/schema validation, and shell syntax checking.
- Example `--help` and argument validation; example keyword arguments checked against the real pipeline signature.
- Read-only import check of segmentation and feature-extraction modules in PSI's existing Python 3.10.18 environment; NMCO was available.
- Local documentation-link checks and a scan for common credential patterns in the prepared source.

The import check emitted dependency deprecation and CUDA-library registration warnings but completed successfully. No microscopy batch, feature-value audit, model training, GPU inference, or fresh environment installation was run. The checked environment's installed versions differ from the older exported `vaenuclei_env.yml`; see [environment notes](environment.md).
