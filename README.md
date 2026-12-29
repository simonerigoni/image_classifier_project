# Image Classifier Project

[![CI](https://github.com/simonerigoni/image_classifier_project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/simonerigoni/image_classifier_project/actions/workflows/ci.yml?query=branch%3Amain) [![License](https://img.shields.io/github/license/simonerigoni/image_classifier_project)](LICENSE.md) [![Python](https://img.shields.io/badge/python-3.14-blue)](pyproject.toml) [![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv) [![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit) [![Renovate](https://img.shields.io/badge/renovate-enabled-brightgreen?logo=renovatebot)](https://renovatebot.com)

## Introduction

This project is part of The [Udacity](https://eu.udacity.com/) Data Scientist Nanodegree Program which is composed by:

* Term 1
    * Supervised Learning
    * Deep Learning
    * Unsupervised Learning
* Term 2
    * Write A Data Science Blog Post
    * Disaster Response Pipelines
    * Recommendation Engines

The goal of this project is to train an image classifier to recognize different species of flowers.

## Software and Libraries

This project uses Python 3.14 and the most important packages are:

- [NumPy](http://www.numpy.org/)
- [Pandas](http://pandas.pydata.org)
- [Matplotlib](http://matplotlib.org/)
- [seaborn](https://seaborn.pydata.org/)
- [PyTorch](https://pytorch.org/)
- [scikit-learn](http://scikit-learn.org/stable/)
- [dash](https://plot.ly/dash/)

If your system support CUDA make sure to follow this [guide](https://pytorch.org/get-started/locally/). 

Check if your system has an NVIDIA GPU and CUDA installed with the command `nvidia-smi`. In my case I have CUDA version 13.0. 

![pytorch](images/pytorch.JPG)

## Data

Have a look at the `data` folder and its [DATA.md](data/DATA.md) file.

## Local configuration

To set up a local environment and install all dependencies, run `uv sync` from the project folder.

Then run the checks with:

```bash
uv run pre-commit run --all-files
uv run pytest
```

## Code Quality

Code quality is maintained through automated checks and linting using pre-commit.

Pre-commit is a framework for managing and maintaining multi-language pre-commit hooks. A pre-commit hook is a script that runs before a commit operation in a version control system. This allows to shift left code quality checks and remediations. You can change the hooks by updating the file `.pre-commit-config.yaml`.

To trigger the pre-commit hooks without an actual commit you can run `pre-commit run --all-files -v`.

It is also possible to run manually the individual tools:

- `uv run ruff check --fix`
- `uv run ruff format .`
- `uv run pyright .`

## Testing

Tests are implemented using `pytest` and coverage is tracked with `pytest-cov`. See [tests/TESTS.md](tests/TESTS.md) for how to run them and what each test file covers; the coverage report is in [tests/COVERAGE.md](tests/COVERAGE.md).

## Running the code

Following the project instructions I have completed the provided notebook `image_classifier_project.ipynb`

Then I have used this notebook to write the scripts:

1. `train.py.py`
2. `predict.py`

Finally I have developed `image_classifier_project.py` to put everything toghether.

To make the project a bit more interactive I developed also the  dash application `dash_app.py`.

### Notebook

`image_classifier_project.ipynb` is a [Jupyter Notebook](http://ipython.org/notebook.html). 

### Console

You can run `python image_classifier_project.py`.

### Web app

You can run `python dash_app.py` to start the dash application. The default url to connect to it is http://127.0.0.1:8050/.

In any case if the **data/checkpoint.pth** is not found the code will train the model, save it and load it to be able to classify images in real time.

![Flowchart](images/flowchart.png)

Flowchart made using [draw.io](https://about.draw.io/)

All the modules provide the help funcionality provided by [argparse](https://docs.python.org/3/library/argparse.html) module.

If while training the classifier you get `RuntimeError: CUDA out of memory. Tried to allocate ... ` try reducing your `BATCH_SIZE`. More info [here](https://stackoverflow.com/questions/61234957/how-to-solve-cuda-out-of-memory-tried-to-allocate-xxx-mib-in-pytorch)

## Results

The dash application 

![Home](images/home.JPG)

When no image is give in input the application gives an overview of the dataset in the home page

![Overview of Training Dataset](images/overview_training_dataset.JPG)

When an image is submitted with the **Classify Message** button the resulting categories are shown

![Classification Result](images/classification_result.JPG)

## List of activities

In the [TODO.md](TODO.md) file you can find the list of tasks and ongoing activities.

## Licensing and Acknowledgements

Have a look at [LICENSE.md](LICENSE.md) and many thanks to [Udacity](https://eu.udacity.com/) for the dataset. More information about the licensing of the data can be found [here](http://www.robots.ox.ac.uk/~vgg/data/flowers/102/index.html).

## Outro

I hope this repository was interesting and thank you for taking the time to check it out. On my website you can find an [article](https://www.simonerigoni.net/blog/do-you-know-this-flower-image-classifier-using-pytorch) about it, on Medium a [story](https://medium.com/@simone-rigoni01/do-you-know-this-flower-image-classifier-using-pytorch-1d45c3a3df1c) and on my Blogspot you can find the same [post](https://simonerigoni01.blogspot.com/2027/02/conosci-questo-fiore-classificatore-di.html) in Italian. Let me know if you have any question and if you like the content that I create feel free to [buy me a coffee](https://www.buymeacoffee.com/simonerigoni).
