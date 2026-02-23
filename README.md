This is a well-annotated 2D-3D facial dataset to support 3D facial beauty analysis. 

The dataset includes 400 faces with corresponding 2D images and 3D face models, rated by 50 volunteers, providing a benchmark dataset for advancing research in 3D-based facial beauty analysis. The 2D image are celect from [SCUT-FBP5500 dataset](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release), we choose a balance sub-dataset and do 3D reconstruction to obtain 3D face models.

Our data folder includes AF, AM, CF and CM four groups and each one have following folders: detection (five landmarks for each face, i.e., eyes, nose and mouth), image (2D face images), mat (the parameters related to 3D reconstruction), mesh (the reconstruted 3D faces) and render (the rendered images).

Our score folder includes three Excel files, i.e., 2D-3Drating_detail.xlsx, 2D_Average.xlsx and 3D_Average.xlsx. They are the scores rated by our 50 volunteers.
```
CUHKSZ-3D-2DFaces
│
└─── data
    │
    └─── AF
          │
          └─── detections
          │
          └─── image
          │
          └─── mat
          │
          └─── mesh
          │
          └─── render
    │
    └─── AM
    |
    └─── ...

│
└─── score
```

For facial attractiveness prediction, we recommond to use BFM-based methods like [**Deep3D**](https://github.com/sicxu/Deep3DFaceRecon_pytorch) for 3D facial reconstruction model, then you need to save lm3d68 and lm68 for the following analysis.
Once you get these 2D and 3D landmarks, you can train your predition model using `3drafa_mebeauty.py` and `3drafa_scut.py`

## Citation

If you use our data or findings in your research, please consider citing our paper:

> **Crucial and Irreplaceable 3D Features for Facial Beauty Analysis**

```bibtex
@article{xie2025crucial,
  title={Crucial and Irreplaceable 3D Features for Facial Beauty Analysis},
  author={Xie, Yuan and Sun, Yahan and Peng, Tianhao and Zhang, David},
  journal={Knowledge-Based Systems},
  pages={114675},
  year={2025},
  publisher={Elsevier}
}
```
