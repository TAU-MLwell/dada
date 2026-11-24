# Third-party notices

## Microsoft GaitAndBalanceApp

Parts of DADA's metric definitions were adapted from Microsoft's GaitAndBalanceApp
(<https://github.com/microsoft/GaitAndBalanceApp>), the reference implementation of Huang, Ofek &
Gilad-Bachrach, *Measuring Sway with Markerless Depth Camera* (Microsoft Research, 2019). The
adapted parts are:

- the 95% confidence ellipse (scale 2.4477) and its "circumference" term (`dada/extractor.py`);
- the Hamming window, the periodogram normalisation, the low-frequency cutoff and the spectral
  statistics (`dada/components.py`).

DADA re-implements these in Python and changes the planar spectrum and the spectral definitions
(see the docstrings). GaitAndBalanceApp is distributed under the following licence:

```
MIT License

Copyright (c) Microsoft Corporation. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE
```
