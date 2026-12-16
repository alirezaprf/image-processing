# Digital Image Processing

Four university notebooks from **14 November 2023 to 25 January 2024**. I used NumPy and OpenCV to explore how contrast, frequency, shape and connectivity affect what you can pick out of an image.

| Notebook and original date | Input | Result |
| --- | --- | --- |
| [Intensity transforms](notebooks/01-intensity.ipynb) · 14 Nov 2023<br>Histogram equalization expands the gray levels from 85–123 to 1–255. | ![Two dim overlapping circles](examples/contrast-input.png) | ![More contrast between the circles and their intersection](examples/contrast-output.png) |
| [Frequency filters](notebooks/02-frequency.ipynb) · 3 Dec 2023<br>A Gaussian low-pass filter suppresses the stripes and softens the edges. | ![Circles with vertical stripes](examples/filter-input.png) | ![Smoothed circles](examples/filter-output.png) |
| [Restoration and morphology](notebooks/03-morphology.ipynb) · 24 Dec 2023<br>A horizontal 1 × 15 opening keeps the rows of a grid. | ![White grid on black](examples/lines-input.png) | ![Seven horizontal lines](examples/lines-output.png) |
| [Edges and segmentation](notebooks/04-segmentation.ipynb) · 25 Jan 2024<br>Both rings have the same intensity. Only the left ring connects to the seed. | ![Two gray rings](examples/region-input.png) | ![Mask of the left ring](examples/region-output.png) |

## Reproduce the examples

With Python 3.11–3.13 in a virtual environment, run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python examples.py
python -m unittest -v
```

[examples.py](examples.py) builds the test patterns and writes the eight PNGs above to [examples/](examples/). The frequency filter uses a cutoff of 14. Region growing starts at row 72, column 18 with four neighbors and a tolerance of 10 gray levels.

## About the notebooks

The dates come from the original files’ last modification times in UTC. The notebooks keep the solution code and Persian explanations. I removed identifying details, assignment setup, download cells and saved outputs for publication. The original course images are omitted, so some notebook cells need external files.

The examples are a later addition. [methods.py](methods.py) copies the histogram, Gaussian filter and region-growing functions verbatim and wraps the two line filters in a function. The examples run without the course files.

[MIT license](LICENSE)
