import os
import time
import numpy as np
import pandas as pd
import optuna
import joblib
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_score, KFold
from scipy.stats import pearsonr
import random
import scipy.io as sio
from sklearn.preprocessing import StandardScaler
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--use3d', type=str, default="true", help="If true, use all 3D and 2D features; if false, use only 2D features")
args = parser.parse_args()
use3d = args.use3d.lower() == "true"


seed = 42
np.random.seed(seed)
random.seed(seed)

def angle_between(v1, v2):
    """compute the angle between two vectors"""
    denom = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8
    cos_val = np.dot(v1, v2) / denom
    return np.degrees(np.arccos(np.clip(cos_val, -1, 1)))

def extract_features(mat_file):
    """
    calculate features:
     3D part (lm3d68):
         F1-F37, A1-A34, D1-D18
     2D part (lm68):
         f1-f35, a1-a25, a27, a28, a29, a31
    """
    data = sio.loadmat(mat_file)
    lm3d = np.squeeze(data['lm3d68'])  # shape: (68, 3)
    lm2d = np.squeeze(data['lm68'])    # shape: (68, 2)

    feats = {}
    # -------- 3D part, extract from lm3d --------
    # Distance features (F1~F37)
    feats['F1']  = np.linalg.norm(lm3d[39] - lm3d[42])
    feats['F2']  = (np.linalg.norm(lm3d[36] - lm3d[39]) + np.linalg.norm(lm3d[45] - lm3d[42])) / 2
    feats['F3']  = (np.linalg.norm(lm3d[37] - lm3d[41]) + np.linalg.norm(lm3d[38] - lm3d[40]) +
                    np.linalg.norm(lm3d[43] - lm3d[47]) + np.linalg.norm(lm3d[44] - lm3d[46])) / 4
    feats['F4']  = np.linalg.norm(lm3d[31] - lm3d[35])
    feats['F5']  = np.linalg.norm(lm3d[51] - lm3d[62])
    feats['F6']  = np.linalg.norm(lm3d[66] - lm3d[57])
    feats['F7']  = (np.linalg.norm(lm3d[48] - lm3d[54]) + np.linalg.norm(lm3d[60] - lm3d[64])) / 2
    feats['F8']  = (np.linalg.norm(lm3d[17] - lm3d[21]) + np.linalg.norm(lm3d[22] - lm3d[26])) / 2
    feats['F9']  = np.linalg.norm(lm3d[0] - lm3d[16])
    feats['F10'] = np.linalg.norm(lm3d[4] - lm3d[12])
    feats['F11'] = np.linalg.norm(lm3d[1] - lm3d[15])
    feats['F12'] = np.linalg.norm(lm3d[2] - lm3d[14])
    feats['F13'] = np.linalg.norm(lm3d[3] - lm3d[13])
    feats['F14'] = np.linalg.norm(lm3d[5] - lm3d[11])
    feats['F15'] = np.linalg.norm(lm3d[6] - lm3d[10])
    feats['F16'] = np.linalg.norm(lm3d[7] - lm3d[9])
    feats['F17'] = np.linalg.norm(lm3d[41] - lm3d[46])
    feats['F18'] = np.linalg.norm(lm3d[5] - lm3d[57])
    feats['F19'] = np.linalg.norm(lm3d[5] - lm3d[55])
    feats['F20'] = np.linalg.norm(lm3d[37] - lm3d[38])
    feats['F21'] = np.linalg.norm(lm3d[43] - lm3d[44])
    feats['F22'] = np.linalg.norm(lm3d[4] - lm3d[54])
    feats['F23'] = np.linalg.norm(lm3d[12] - lm3d[48])
    feats['F24'] = np.linalg.norm(lm3d[9] - lm3d[57])
    feats['F25'] = np.linalg.norm(lm3d[7] - lm3d[57])
    feats['F26'] = np.linalg.norm(lm3d[4] - lm3d[56])
    feats['F27'] = np.linalg.norm(lm3d[4] - lm3d[66])
    feats['F28'] = np.linalg.norm(lm3d[42] - lm3d[45])
    feats['F29'] = np.linalg.norm(lm3d[10] - lm3d[66])
    feats['F30'] = np.linalg.norm(lm3d[6] - lm3d[66])
    feats['F31'] = np.linalg.norm(lm3d[4] - lm3d[57])
    feats['F32'] = np.linalg.norm(lm3d[27] - lm3d[35])
    feats['F33'] = np.linalg.norm(lm3d[27] - lm3d[31])
    feats['F34'] = np.linalg.norm(lm3d[27] - lm3d[36])
    feats['F35'] = np.linalg.norm(lm3d[27] - lm3d[45])
    feats['F36'] = np.linalg.norm(lm3d[43] - lm3d[46])
    feats['F37'] = np.linalg.norm(lm3d[41] - lm3d[38])

    # Angle features (A1~A34)
    feats['A1']  = angle_between(lm3d[29] - lm3d[27], lm3d[33] - lm3d[27])
    feats['A2']  = 0.5 * (angle_between(lm3d[2] - lm3d[4], lm3d[5] - lm3d[4]) +
                         angle_between(lm3d[11] - lm3d[12], lm3d[14] - lm3d[12]))
    feats['A3']  = angle_between(lm3d[7] - lm3d[8], lm3d[9] - lm3d[8])
    feats['A4']  = angle_between(lm3d[6] - lm3d[8], lm3d[10] - lm3d[8])
    feats['A5']  = angle_between(lm3d[5] - lm3d[8], lm3d[11] - lm3d[8])
    feats['A6']  = angle_between(lm3d[4] - lm3d[8], lm3d[12] - lm3d[8])
    feats['A7']  = angle_between(lm3d[3] - lm3d[8], lm3d[13] - lm3d[8])
    feats['A8']  = angle_between(lm3d[2] - lm3d[8], lm3d[14] - lm3d[8])
    feats['A9']  = angle_between(lm3d[1] - lm3d[8], lm3d[15] - lm3d[8])
    feats['A10'] = angle_between(lm3d[0] - lm3d[8], lm3d[16] - lm3d[8])
    feats['A11'] = angle_between(lm3d[0] - lm3d[4], lm3d[8] - lm3d[4])
    feats['A12'] = angle_between(lm3d[16] - lm3d[12], lm3d[8] - lm3d[12])
    feats['A13'] = angle_between(lm3d[17] - lm3d[18], lm3d[21] - lm3d[18])
    feats['A14'] = angle_between(lm3d[17] - lm3d[19], lm3d[21] - lm3d[19])
    feats['A15'] = angle_between(lm3d[26] - lm3d[25], lm3d[22] - lm3d[25])
    feats['A16'] = angle_between(lm3d[26] - lm3d[24], lm3d[22] - lm3d[24])
    feats['A17'] = angle_between(lm3d[37] - lm3d[36], lm3d[41] - lm3d[36])
    feats['A18'] = angle_between(lm3d[38] - lm3d[39], lm3d[40] - lm3d[39])
    feats['A19'] = angle_between(lm3d[36] - lm3d[37], lm3d[39] - lm3d[37])
    feats['A20'] = angle_between(lm3d[36] - lm3d[38], lm3d[39] - lm3d[38])
    feats['A21'] = angle_between(lm3d[44] - lm3d[45], lm3d[46] - lm3d[45])
    feats['A22'] = angle_between(lm3d[43] - lm3d[42], lm3d[47] - lm3d[42])
    feats['A23'] = angle_between(lm3d[42] - lm3d[44], lm3d[45] - lm3d[44])
    feats['A24'] = angle_between(lm3d[42] - lm3d[43], lm3d[45] - lm3d[43])
    feats['A25'] = angle_between(lm3d[31] - lm3d[30], lm3d[35] - lm3d[30])
    feats['A26'] = angle_between(lm3d[31] - lm3d[27], lm3d[35] - lm3d[27])
    feats['A27'] = angle_between(lm3d[27] - lm3d[30], lm3d[33] - lm3d[30])
    feats['A28'] = angle_between(lm3d[27] - lm3d[29], lm3d[33] - lm3d[29])
    feats['A29'] = angle_between(lm3d[31] - lm3d[33], lm3d[35] - lm3d[33])
    feats['A30'] = angle_between(lm3d[29] - lm3d[30], lm3d[33] - lm3d[30])
    feats['A31'] = angle_between(lm3d[60] - lm3d[57], lm3d[64] - lm3d[57])
    feats['A32'] = angle_between(lm3d[60] - lm3d[66], lm3d[64] - lm3d[66])
    feats['A33'] = angle_between(lm3d[48] - lm3d[62], lm3d[54] - lm3d[62])
    feats['A34'] = angle_between(lm3d[48] - lm3d[51], lm3d[54] - lm3d[51])

    # Depth features (D1~D18) based on the plane formed by lm3d[17], lm3d[26] and lm3d[8]
    a_vec = lm3d[17] - lm3d[8]
    b_vec = lm3d[26] - lm3d[8]
    n_vec = np.cross(b_vec, a_vec)
    n_norm = np.linalg.norm(n_vec) + 1e-8
    def d_val(p):
        return np.dot(p, n_vec) / n_norm
    feats['D1']  = (d_val(lm3d[37] - lm3d[8]) + d_val(lm3d[38] - lm3d[8]) +
                    d_val(lm3d[40] - lm3d[8]) + d_val(lm3d[41] - lm3d[8]) +
                    d_val(lm3d[43] - lm3d[8]) + d_val(lm3d[44] - lm3d[8]) +
                    d_val(lm3d[46] - lm3d[8]) + d_val(lm3d[47] - lm3d[8])) / 8
    feats['D2']  = (d_val(lm3d[36] - lm3d[8]) + d_val(lm3d[39] - lm3d[8]) +
                    d_val(lm3d[42] - lm3d[8]) + d_val(lm3d[45] - lm3d[8])) / 4
    feats['D3']  = d_val(lm3d[27] - lm3d[8])
    feats['D4']  = d_val(lm3d[30] - lm3d[8])
    feats['D5']  = d_val(lm3d[33] - lm3d[8])
    feats['D6']  = d_val(lm3d[51] - lm3d[8])
    feats['D7']  = d_val(lm3d[62] - lm3d[8])
    feats['D8']  = d_val(lm3d[57] - lm3d[8])
    feats['D9']  = d_val(lm3d[66] - lm3d[8])
    feats['D10'] = (d_val(lm3d[18] - lm3d[8]) + d_val(lm3d[25] - lm3d[8])) / 2
    feats['D11'] = (d_val(lm3d[19] - lm3d[8]) + d_val(lm3d[24] - lm3d[8])) / 2
    feats['D12'] = (d_val(lm3d[20] - lm3d[8]) + d_val(lm3d[23] - lm3d[8])) / 2
    feats['D13'] = (d_val(lm3d[21] - lm3d[8]) + d_val(lm3d[22] - lm3d[8])) / 2
    feats['D14'] = d_val(lm3d[28] - lm3d[8])
    feats['D15'] = d_val(lm3d[29] - lm3d[8])
    feats['D16'] = (d_val(lm3d[2] - lm3d[8]) + d_val(lm3d[14] - lm3d[8])) / 2
    feats['D17'] = (d_val(lm3d[4] - lm3d[8]) + d_val(lm3d[12] - lm3d[8])) / 2
    feats['D18'] = (d_val(lm3d[6] - lm3d[8]) + d_val(lm3d[11] - lm3d[8])) / 2

    # -------- 2D part, extract from lm2d --------
    # Distance features (f1~f35)
    feats['f1']  = np.linalg.norm(lm2d[39] - lm2d[42])
    feats['f2']  = (np.linalg.norm(lm2d[36] - lm2d[39]) + np.linalg.norm(lm2d[45] - lm2d[42])) / 2
    feats['f3']  = (np.linalg.norm(lm2d[37] - lm2d[41]) + np.linalg.norm(lm2d[38] - lm2d[40]) +
                    np.linalg.norm(lm2d[43] - lm2d[47]) + np.linalg.norm(lm2d[44] - lm2d[46])) / 4
    feats['f4']  = np.linalg.norm(lm2d[31] - lm2d[35])
    feats['f5']  = np.linalg.norm(lm2d[51] - lm2d[62])
    feats['f6']  = np.linalg.norm(lm2d[66] - lm2d[57])
    feats['f7']  = (np.linalg.norm(lm2d[48] - lm2d[54]) + np.linalg.norm(lm2d[60] - lm2d[64])) / 2
    feats['f8']  = (np.linalg.norm(lm2d[17] - lm2d[21]) + np.linalg.norm(lm2d[22] - lm2d[26])) / 2
    feats['f9']  = np.linalg.norm(lm2d[0] - lm2d[16])
    feats['f10'] = np.linalg.norm(lm2d[4] - lm2d[12])
    feats['f11'] = np.linalg.norm(lm2d[1] - lm2d[15])
    feats['f12'] = np.linalg.norm(lm2d[2] - lm2d[14])
    feats['f13'] = np.linalg.norm(lm2d[3] - lm2d[13])
    feats['f14'] = np.linalg.norm(lm2d[5] - lm2d[11])
    feats['f15'] = np.linalg.norm(lm2d[6] - lm2d[10])
    feats['f16'] = np.linalg.norm(lm2d[7] - lm2d[9])
    feats['f17'] = np.linalg.norm(lm2d[28] - lm2d[33])
    feats['f18'] = np.linalg.norm(lm2d[50] - lm2d[61])
    feats['f19'] = np.linalg.norm(lm2d[12] - lm2d[25])
    feats['f20'] = np.linalg.norm(lm2d[28] - lm2d[51])
    feats['f21'] = np.linalg.norm(lm2d[3] - lm2d[33])
    feats['f22'] = np.linalg.norm(lm2d[13] - lm2d[33])
    feats['f23'] = np.linalg.norm(lm2d[28] - lm2d[62])
    feats['f24'] = np.linalg.norm(lm2d[27] - lm2d[53])
    feats['f25'] = np.linalg.norm(lm2d[27] - lm2d[49])
    feats['f26'] = np.linalg.norm(lm2d[32] - lm2d[60])
    feats['f27'] = np.linalg.norm(lm2d[34] - lm2d[64])
    feats['f28'] = np.linalg.norm(lm2d[11] - lm2d[23])
    feats['f29'] = np.linalg.norm(lm2d[12] - lm2d[23])
    feats['f30'] = np.linalg.norm(lm2d[32] - lm2d[61])
    feats['f31'] = np.linalg.norm(lm2d[33] - lm2d[62])
    feats['f32'] = np.linalg.norm(lm2d[28] - lm2d[30])
    feats['f33'] = np.linalg.norm(lm2d[28] - lm2d[47])
    feats['f34'] = np.linalg.norm(lm2d[28] - lm2d[40])
    feats['f35'] = np.linalg.norm(lm2d[29] - lm2d[62])

    # Angle features (a1~a25, a27, a28, a29, a31) 
    feats['a1']  = angle_between(lm2d[29] - lm2d[27], lm2d[33] - lm2d[27])
    feats['a2']  = 0.5 * (angle_between(lm2d[2] - lm2d[4], lm2d[5] - lm2d[4]) +
                         angle_between(lm2d[11] - lm2d[12], lm2d[14] - lm2d[12]))
    feats['a3']  = angle_between(lm2d[7] - lm2d[8], lm2d[9] - lm2d[8])
    feats['a4']  = angle_between(lm2d[6] - lm2d[8], lm2d[10] - lm2d[8])
    feats['a5']  = angle_between(lm2d[5] - lm2d[8], lm2d[11] - lm2d[8])
    feats['a6']  = angle_between(lm2d[4] - lm2d[8], lm2d[12] - lm2d[8])
    feats['a7']  = angle_between(lm2d[3] - lm2d[8], lm2d[13] - lm2d[8])
    feats['a8']  = angle_between(lm2d[2] - lm2d[8], lm2d[14] - lm2d[8])
    feats['a9']  = angle_between(lm2d[1] - lm2d[8], lm2d[15] - lm2d[8])
    feats['a10'] = angle_between(lm2d[0] - lm2d[8], lm2d[16] - lm2d[8])
    feats['a11'] = angle_between(lm2d[0] - lm2d[4], lm2d[8] - lm2d[4])
    feats['a12'] = angle_between(lm2d[16] - lm2d[12], lm2d[8] - lm2d[12])
    feats['a13'] = angle_between(lm2d[17] - lm2d[18], lm2d[21] - lm2d[18])
    feats['a14'] = angle_between(lm2d[17] - lm2d[19], lm2d[21] - lm2d[19])
    feats['a15'] = angle_between(lm2d[26] - lm2d[25], lm2d[22] - lm2d[25])
    feats['a16'] = angle_between(lm2d[26] - lm2d[24], lm2d[22] - lm2d[24])
    feats['a17'] = angle_between(lm2d[37] - lm2d[36], lm2d[41] - lm2d[36])
    feats['a18'] = angle_between(lm2d[38] - lm2d[39], lm2d[40] - lm2d[39])
    feats['a19'] = angle_between(lm2d[36] - lm2d[37], lm2d[39] - lm2d[37])
    feats['a20'] = angle_between(lm2d[36] - lm2d[38], lm2d[39] - lm2d[38])
    feats['a21'] = angle_between(lm2d[44] - lm2d[45], lm2d[46] - lm2d[45])
    feats['a22'] = angle_between(lm2d[43] - lm2d[42], lm2d[47] - lm2d[42])
    feats['a23'] = angle_between(lm2d[42] - lm2d[44], lm2d[45] - lm2d[44])
    feats['a24'] = angle_between(lm2d[42] - lm2d[43], lm2d[45] - lm2d[43])
    feats['a25'] = angle_between(lm2d[31] - lm2d[30], lm2d[35] - lm2d[30])
    feats['a27'] = angle_between(lm2d[27] - lm2d[30], lm2d[33] - lm2d[30])
    feats['a28'] = angle_between(lm2d[27] - lm2d[29], lm2d[33] - lm2d[29])
    feats['a29'] = angle_between(lm2d[31] - lm2d[33], lm2d[35] - lm2d[33])
    feats['a31'] = angle_between(lm2d[60] - lm2d[57], lm2d[64] - lm2d[57])

    # define feature order, in the order of MATLAB file:
    # 3D: F1~F37, A1~A34, D1~D18; 2D: f1~f35, a1~a25, a27, a28, a29, a31
    feature_order = (['F' + str(i) for i in range(1, 38)] +
                     ['A' + str(i) for i in range(1, 35)] +
                     ['D' + str(i) for i in range(1, 19)] +
                     ['f' + str(i) for i in range(1, 36)] +
                     (['a' + str(i) for i in range(1, 26)] + ['a27', 'a28', 'a29', 'a31']))

    return [feats[name] for name in feature_order]

# define feature column names, keep consistent with MATLAB file variable names
FEATURE_NAMES = (['F' + str(i) for i in range(1, 38)] +
                 ['A' + str(i) for i in range(1, 35)] +
                 ['D' + str(i) for i in range(1, 19)] +
                 ['f' + str(i) for i in range(1, 36)] +
                 (['a' + str(i) for i in range(1, 26)] + ['a27', 'a28', 'a29', 'a31']))
    
# select features based on the --use3d parameter
if use3d:
    selected_features = FEATURE_NAMES
else:
    selected_features = ['f' + str(i) for i in range(1, 36)] + (['a' + str(i) for i in range(1, 26)] + ['a27', 'a28', 'a29', 'a31'])


def process_list(file_path, mat_folder):
    data = []
    times = []
    with open(file_path, 'r') as f:
        lines = f.readlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        fname = parts[0]
        score = float(parts[1])
        mat_file = os.path.join(mat_folder, fname.replace('.jpg', '.mat'))
        if not os.path.exists(mat_file):
            continue
        t0 = time.time()
        # feats = extract_features(mat_file)
        
        try:
            feats = extract_features(mat_file)
        except Exception as e:
            print(f"[ERROR] Failed to read {mat_file}: {e}")
            continue

        t1 = time.time()
        times.append((t1 - t0) * 1000)
        rec = {'filename': fname, 'score': score}
        for name, v in zip(FEATURE_NAMES, feats):
            rec[name] = v
        data.append(rec)
    return pd.DataFrame(data), times

##### expression (natural pose)
# mat_folder_train = "/3DRAFA_data/SCUT-FBP5500/coefficient_mat/expression/anger/"
# mat_folder_train = "/3DRAFA_data/SCUT-FBP5500/coefficient_mat/expression/laugh/"
# mat_folder_train = "/3DRAFA_data/SCUT-FBP5500/coefficient_mat/expression/neutral/"
# mat_folder_train = "/3DRAFA_data/SCUT-FBP5500/coefficient_mat/expression/surprised/"

##### pose (natural expression)
# mat_folder_train = "/3DRAFA_data/SCUT-FBP5500/coefficient_mat/pose/down/"
# mat_folder_train = "/3DRAFA_data/SCUT-FBP5500/coefficient_mat/pose/up/"
# mat_folder_train = "/3DRAFA_data/SCUT-FBP5500/coefficient_mat/pose/left/"
# mat_folder_train = "/3DRAFA_data/SCUT-FBP5500/coefficient_mat/pose/right/"
mat_folder_train = "your_reconstruction_3D_facial_coefficient_mat_folder"

train_list_file = '/SCUT-FBP5500-Database-Release/train_test_files/split_of_60%training and 40%testing/train.txt'
test_list_file = '/SCUT-FBP5500-Database-Release/train_test_files/split_of_60%training and 40%testing/test.txt'

# process training and testing sets separately
df_train, t_train = process_list(train_list_file, mat_folder_train)
df_test, t_test = process_list(test_list_file, mat_folder_train)

# merge data and save to Excel
df_all = pd.concat([df_train, df_test], ignore_index=True)
df_all.to_excel('RAFA.xlsx', index=False)
print("Features saved to RAFA.xlsx")

# calculate average feature extraction time
avg_extraction_time = np.mean(t_train)
print(f"Average feature extraction time: {avg_extraction_time:.2f} ms")

# get features and labels from DataFrame
X_train = df_train[selected_features].values
y_train = df_train['score'].values
X_test = df_test[selected_features].values
y_test = df_test['score'].values


# normalize features and save scaler object for later use
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
joblib.dump(scaler, '3d_rafa_scaler.pkl')
print("Scaler saved to 3d_rafa_scaler.pkl")


def objective(trial):
    C = trial.suggest_loguniform('C', 1e-3, 1e3)
    epsilon = trial.suggest_uniform('epsilon', 0.0, 1.0)
    gamma = trial.suggest_loguniform('gamma', 1e-4, 1e1)
    svr = SVR(kernel='rbf', C=C, epsilon=epsilon, gamma=gamma)
    svr.fit(X_train, y_train)
    y_pred = svr.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    return mae

study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed))
study.optimize(objective, n_trials=10)
best_params = study.best_params

svr_model = SVR(kernel='rbf', C=best_params['C'], epsilon=best_params['epsilon'], gamma=best_params['gamma'])
svr_model.fit(X_train, y_train)

prediction_times = []
y_pred = []
for x in X_test:
    x = x.reshape(1, -1)
    start = time.time()
    pred = svr_model.predict(x)
    prediction_times.append((time.time() - start) * 1000)
    y_pred.append(pred[0])
y_pred = np.array(y_pred)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
pc, _ = pearsonr(y_test, y_pred)
avg_prediction_time = np.mean(prediction_times)

n_support = svr_model.support_vectors_.shape[0]
n_features = svr_model.support_vectors_.shape[1]
param_count = n_support * n_features

print("\nTesting set evaluation results:")
print(f"Model parameter count: {param_count} (about {param_count/1e6:.4f} M)")
print(f"Pearson correlation coefficient (PC): {pc:.4f}")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"Average feature extraction time: {avg_extraction_time:.2f} ms")
print(f"Average prediction time per image: {avg_prediction_time:.2f} ms")




# -------------------- save model --------------------
model_filename = "3drafa.pkl"
joblib.dump(svr_model, model_filename)
print(f"\nModel saved to {model_filename}")
