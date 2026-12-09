# ARCANGEL notebook

`ARCANGEL1_0_2.ipynb` is a two-cell Google Colab notebook: a Colab badge/overview cell and one large Python code cell.
The 14.6 MB file is kept out of Git and attached to the
[`large-files-v1`](https://github.com/ActiveInferenceInstitute/GEN24/releases/tag/large-files-v1)
release; restore it at the repository root with `scripts/fetch_release_assets.sh`, which
checks its SHA-256 against [`../assets/release-manifest.tsv`](../assets/release-manifest.tsv).
Upload the restored file to Colab; its embedded Colab badge points at the historical
in-repository path, which no longer resolves.

The code cell:

- mounts Google Drive at `/content/drive`;
- imports scientific and machine-learning libraries including NumPy, SciPy, scikit-learn, TensorFlow, PyTorch, NetworkX, scikit-image, tqdm, pandas, and Matplotlib;
- configures random seeds and CPU behavior;
- defines preprocessing utilities and cognitive/problem-solving classes; and
- loads training/evaluation challenge data before running an evaluation flow.

The notebook prints library versions and evaluation progress. It should be opened in Google Colab or another environment with the same dependencies and access to the expected Drive-mounted data. The repository does not include a requirements file specifically for this notebook or the challenge data it expects.

The notebook is independent of the `GEN-24/` file pipeline and the `NHIM` module. The
[Repository layout](../README.md#repository-layout) section does not list it because it is a
release asset, not a tracked file.
