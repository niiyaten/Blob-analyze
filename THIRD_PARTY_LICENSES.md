# Third-party licensing
Commercial use is permitted under the applicable licenses; redistribution obligations remain.

- OpenCV: Apache-2.0 (https://opencv.org/license/); opencv-python-headless packaging: MIT (https://github.com/opencv/opencv-python). Wheels bundle additional libraries including FFmpeg (LGPL build; inspect actual wheel notices).
- NumPy: BSD-3-Clause (https://numpy.org/doc/stable/license.html)
- SciPy: BSD-3-Clause (https://scipy.org/license.html); wheels include numerical libraries with separate notices.
- PySide6-Essentials and shiboken6: LGPL-3.0/GPL-3.0/commercial alternatives (https://doc.qt.io/qtforpython-6/licenses.html). This app uses Qt Core, Gui and Widgets only. Use the LGPL distribution subject to its conditions or a commercial license. Do not statically bundle Qt or prevent replacement/relinking without appropriate licensing. Distribute required license texts, copyright notices and corresponding source/source offers as applicable, and allow debugging modifications.
- pytest: MIT (development/test only). setuptools: MIT (build only).

This is a preliminary inventory, not a complete third-party notice bundle or legal opinion. Before external/customer distribution, review the exact resolved wheels, transitives, FFmpeg build and codec patent obligations, company OSS rules, and distribution format. Do not assume exe packaging automatically satisfies LGPL. No proprietary video codecs are required by the synthetic MJPG demo.
