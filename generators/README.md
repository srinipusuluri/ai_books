# Book generators

Python (reportlab + matplotlib) scripts that produced the ML Simplified and Deep Learning Simplified PDFs.
`exp*.py` runs the experiments and draws the figures (needs scikit-learn, and PyTorch for deep learning); `book*.py` lays out the PDF; `lib.py` holds the shared layout helpers.
Font and output paths inside the scripts point at the original build machine and need adjusting before reuse.
