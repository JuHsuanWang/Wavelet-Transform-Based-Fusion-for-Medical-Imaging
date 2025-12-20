# Medical Image Fusion System

A CT/MRI image fusion system using Discrete Wavelet Transform (DWT), developed as a final project for Time-Frequency Analysis course.

![User Interface](docs/demo.png)

## Features

- **Wavelet-based fusion**: Uses `db2` wavelet with 2-level decomposition
- **Interactive GUI**: Real-time adjustment of CT/MRI balance
- **Visualization outputs**:
  - Wavelet decomposition pyramid
  - 2D FFT spectrum comparison
- **Color-coded fusion**: Bone (CT) and soft tissue (MRI) highlighted in different colors

## Project Structure

```
├── main.py              # Entry point, GUI logic
├── config.py            # Settings and constants
├── preprocessing.py     # Image preprocessing (mask, enhance)
├── fusion.py            # Wavelet fusion core algorithm
├── visualization.py     # Decomposition, spectrum, UI drawing
├── images/
│   ├── CT/              # CT scan images
│   └── MRI/             # MRI scan images
└── output/              # Generated visualizations
```

## Requirements

```
python >= 3.8
opencv-python
numpy
PyWavelets
```

## Installation

```bash
git clone https://github.com/JuHsuanWang/Wavelet-Transform-Based-Fusion-for-Medical-Imaging.git
cd Medical_Images_Fusion
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

### Controls
- **Balance slider**: Adjust CT/MRI weight ratio
- **Image slider**: Switch between image pairs
- **ESC**: Exit

## Output Examples

### Wavelet Decomposition
![Decomposition](docs/decomposition.png)

### Frequency Spectrum
![Spectrum](docs/spectrum.png)

## Algorithm

The fusion process:
1. **Preprocessing**: Mask generation, MRI enhancement
2. **DWT Decomposition**: 2-level wavelet transform on both images
3. **Coefficient Fusion**:
   - Low-frequency (LL): Maximum selection
   - High-frequency (LH, HL, HH): Weighted maximum based on absolute value
4. **Reconstruction**: Inverse DWT to get fused image

## Course Information

- **Course**: Time-Frequency Analysis and Wavelet Transform
- **Topics Applied**:
  - Discrete Wavelet Transform (Chapter 13)
  - Multi-resolution Analysis (Chapter 11-12)
  - Fourier Transform for spectrum analysis (Chapter 2)

## License

MIT License

## Author

JuHsuanWang (EuniceWang)
