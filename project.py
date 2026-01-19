import cv2
import numpy as np
import os
import glob
import mediapipe as mp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tslearn.svm import TimeSeriesSVC
from tslearn.utils import to_time_series_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import time
from tslearn.preprocessing import TimeSeriesResampler, TimeSeriesScalerMeanVariance
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tslearn.shapelets import LearningShapelets
VIDEO_DIR = "video_dataset"  
OUTPUT_DIR = "output_data"
WIDTH, HEIGHT = 160, 120
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
def map_mediapipe_to_openpose25(mp_landmarks, width, height):
    
    #MediaPipe (33)=OpenPose BODY_25 (25) transformation.
    
    mp_arr = np.array([[lm.x * width, lm.y * height] for lm in mp_landmarks.landmark])
    op_arr = np.zeros((25, 2))

    op_arr[0] = mp_arr[0]   # Nose
    op_arr[15] = mp_arr[2]  # REye
    op_arr[16] = mp_arr[5]  # LEye 
    op_arr[17] = mp_arr[7]  # REar
    op_arr[18] = mp_arr[8]  # LEar
    op_arr[2] = mp_arr[12]  # RShoulder
    op_arr[5] = mp_arr[11]  # LShoulder
    op_arr[3] = mp_arr[14]  # RElbow
    op_arr[6] = mp_arr[13]  # LElbow
    op_arr[4] = mp_arr[16]  # RWrist
    op_arr[7] = mp_arr[15]  # LWrist
    op_arr[9] = mp_arr[24]  # RHip
    op_arr[12] = mp_arr[23] # LHip
    op_arr[10] = mp_arr[26] # RKnee
    op_arr[13] = mp_arr[25] # LKnee
    op_arr[11] = mp_arr[28] # RAnkle
    op_arr[14] = mp_arr[27] # LAnkle
    op_arr[19] = mp_arr[32] # LBigToe
    op_arr[20] = mp_arr[32] # LSmallToe (not in mp so ı used bigtoe)
    op_arr[21] = mp_arr[29] # LHeel
    op_arr[22] = mp_arr[31] # RBigToe
    op_arr[23] = mp_arr[31] # RSmallToe
    op_arr[24] = mp_arr[30] # RHeel

   
    op_arr[1] = (mp_arr[11] + mp_arr[12]) / 2.0 # Neck
    op_arr[8] = (mp_arr[23] + mp_arr[24]) / 2.0 # MidHip

    
    op_norm = op_arr.copy()
    op_norm[:, 0] /= width
    op_norm[:, 1] /= height

    return op_arr, op_norm
def process_video():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    video_files = glob.glob(os.path.join(VIDEO_DIR, "*", "*.avi"))
    
    print(f"Total {len(video_files)} video Files, process...")

    for video_path in video_files:
        filename = os.path.splitext(os.path.basename(video_path))[0]
        
        label = os.path.basename(os.path.dirname(video_path))
        
        cap = cv2.VideoCapture(video_path)
        
        frames_keypoints = []
        frames_norm = []
        frame_indices = []
        
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(img_rgb)
            
            if results.pose_landmarks:
                op_kps, op_norm = map_mediapipe_to_openpose25(results.pose_landmarks, WIDTH, HEIGHT)
                frames_keypoints.append(op_kps)
                frames_norm.append(op_norm)
                frame_indices.append(frame_idx)
            else:
                frames_keypoints.append(np.zeros((25, 2)))
                frames_norm.append(np.zeros((25, 2)))
                frame_indices.append(frame_idx)
                
            frame_idx += 1
            
        cap.release()
        
        
        save_path = os.path.join(OUTPUT_DIR, f"{filename}.npz")
        np.savez(save_path,
                 keypoints=np.array(frames_keypoints), # Shape: (Frames, 25, 2)
                 normalized_keypoints=np.array(frames_norm),
                 frame_indices=np.array(frame_indices),
                 label=label,
                 video_path=video_path)
        
        
        print(f"[{label}] proceed: {filename} | Frames: {len(frame_indices)}")

if __name__ == "__main__":
    process_video()
DATA_PATH = "output_data"
TEST_SIZE = 0.2  
RANDOM_SEED = 42
def load_data(data_path):
    X = []  #features
    y = []  # labels
    
    # npz files
    files = glob.glob(os.path.join(data_path, "*.npz"))
    print(f"{len(files)} files found. loading...")
    
    for file_path in files:
        data = np.load(file_path)
        
        # normalized_keypoints (Frame count, 25, 2) transform to (frame,50)
        kps = data['normalized_keypoints']
        kps_flattened = kps.reshape(kps.shape[0], -1) # (T, 50)
        
        X.append(kps_flattened)
        y.append(str(data['label'])) 
        
    return X, y
X_all, y_all = load_data(DATA_PATH)

# label encoding
le = LabelEncoder()
y_encoded = le.fit_transform(y_all)

# class names
class_names = le.classes_
print("classes:", class_names)


# Stratify=y each class same distriubiton
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_encoded
)

print(f"\nData is ready.!")
print(f"train set length: {len(X_train)} videos")
print(f"Test set length:   {len(X_test)} video")

print(f"example shape: {X_train[0].shape}")
from tslearn.preprocessing import TimeSeriesResampler
print("transform to tslearn...")
X_train_ts = to_time_series_dataset(X_train)
X_test_ts = to_time_series_dataset(X_test)
target_length = 400
resampler = TimeSeriesResampler(sz=target_length)
X_train_resampled = resampler.fit_transform(X_train_ts)

X_test_resampled = resampler.transform(X_test_ts)

print(f"after transformation train set shape: {X_train_resampled.shape}")
print(f"after transformation test set shape: {X_test_resampled.shape}")



zero_series = np.all(X_train_resampled == 0, axis=(1,2))
print("all zeros:", zero_series.sum())



print(X_train_resampled.shape)
print(y_train.shape)
X_train_resampled = np.nan_to_num(X_train_resampled, nan=0.0)
X_test_resampled  = np.nan_to_num(X_test_resampled,  nan=0.0)
#smoothing for svm
X_train_stable = X_train_resampled + 1e-6
X_test_stable  = X_test_resampled + 1e-6

print("\nGAK SVM training...")
start_time = time.time()
for gamma in [0.1,0.3,0.5]:
    gak_svm = TimeSeriesSVC(kernel="gak", gamma=gamma,probability=True)
    gak_svm.fit(X_train_stable, y_train)
    y_pred = gak_svm.predict(X_test_stable)
    print(gamma, accuracy_score(y_test, y_pred))
end_time = time.time()



print("predict started...")
target_length = 200
resampler = TimeSeriesResampler(sz=target_length)
X_train_resampled_ls = resampler.fit_transform(X_train_ts) # tslearn transform
X_test_resampled_ls = resampler.transform(X_test_ts)
#for fast process
selected_joints = [2, 5, 4, 7, 9, 12, 11, 14] 

selected_features = []
for j in selected_joints:
    selected_features.append(j * 2)     # x 
    selected_features.append(j * 2 + 1) # y 

print(f"features {len(selected_features)} ")


X_train_lite = X_train_ts[:, :, selected_features]
X_test_lite = X_test_ts[:, :, selected_features]


target_length_lite = 200 
print(f"target length {target_length_lite} ")

resampler = TimeSeriesResampler(sz=target_length_lite)
X_train_fast = resampler.fit_transform(X_train_lite)
X_test_fast = resampler.transform(X_test_lite)


X_train_fast = np.nan_to_num(X_train_fast, nan=0.0).astype(np.float32)
X_test_fast = np.nan_to_num(X_test_fast, nan=0.0).astype(np.float32)

print(f"new train data {X_train_fast.shape}")
start_time = time.time()
shapelet_model = LearningShapelets(n_shapelets_per_size={10: 5, 20: 5},
                                   max_iter=50,
                                   verbose=1,
                                   scale=True,
                                   random_state=42)


shapelet_model.fit(X_train_fast, y_train)
X_train_transformed = shapelet_model.transform(X_train_fast)
X_test_transformed = shapelet_model.transform(X_test_fast)

print(f"shapelet transform new data shape: {X_train_transformed.shape}")
print(f"Shapelet total time: {time.time() - start_time:.2f} sn")
device = torch.device("cpu")


# Numpy transform to PyTorch 
X_train_tensor = torch.tensor(X_train_transformed, dtype=torch.float32).to(device)
y_train_tensor = torch.tensor(y_train, dtype=torch.long).to(device)

X_test_tensor = torch.tensor(X_test_transformed, dtype=torch.float32).to(device)
y_test_tensor = torch.tensor(y_test, dtype=torch.long).to(device)

# DataLoader for data batches
batch_size = 32
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
class modelMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(modelMLP, self).__init__()
        
        self.layer1 = nn.Linear(input_dim, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2) # for annoying overfitting
        self.layer2 = nn.Linear(32, 16)
        self.output = nn.Linear(16, num_classes)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        x = self.relu(x)
        x = self.output(x)
        return x
input_dim = X_train_transformed.shape[1] #input as shapelet number
num_classes = 6 # class size
model_mlp = modelMLP(input_dim, num_classes).to(device)

# Loss ve Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_mlp.parameters(), lr=0.001)
num_epochs = 100
print("\nMLP training...")

loss_history = []

for epoch in range(num_epochs):
    model_mlp.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        optimizer.zero_grad()           # Gradient reset
        outputs = model_mlp(inputs)     
        loss = criterion(outputs, labels) # loss
        loss.backward()                 # backward
        optimizer.step()                # update the weights
        running_loss += loss.item()

    loss_history.append(running_loss / len(train_loader))

    if (epoch+1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")
model_mlp.eval()
with torch.no_grad():
    outputs = model_mlp(X_test_tensor)
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == y_test_tensor).sum().item()
    accuracy = correct / y_test_tensor.size(0)
print(f"\nShapelets + MLP accuracy: %{accuracy*100:.2f}")
device = torch.device("cpu")


# X shape: (N_samples, Time_steps, N_features)
X_train_tensor = torch.tensor(X_train_resampled, dtype=torch.float32).to(device)
y_train_tensor = torch.tensor(y_train, dtype=torch.long).to(device)

X_test_tensor = torch.tensor(X_test_resampled, dtype=torch.float32).to(device)
y_test_tensor = torch.tensor(y_test, dtype=torch.long).to(device)

# DataLoader
batch_size = 32
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
class modelLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim):
        super(modelLSTM, self).__init__()

        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim

        # LSTM layer
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, layer_dim, batch_first=True)

        # classification layer
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x shape: (batch_size, seq_length, input_dim)

        # initial states
        h0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).to(device)
        c0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).to(device)

        # LSTM forward 
        # out shape: (batch_size, seq_length, hidden_dim)
        out, (hn, cn) = self.lstm(x, (h0, c0))

        
        # Many-to-one
        out = self.fc(out[:, -1, :])
        return out
input_dim = 50      # number of features 
hidden_dim = 64    
layer_dim = 1       
output_dim = 6      

model_lstm = modelLSTM(input_dim, hidden_dim, layer_dim, output_dim).to(device)

# Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_lstm.parameters(), lr=0.001)


num_epochs = 20
print(f"LSTM training...")

for epoch in range(num_epochs):
    model_lstm.train()
    running_loss = 0.0

    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model_lstm(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    if (epoch+1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")
model_lstm.eval()
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model_lstm(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"\nLSTM accuracy: %{100 * correct / total:.2f}")
class modelCNN(nn.Module):
    def __init__(self, num_features, num_classes):
        super(modelCNN, self).__init__()
        
        
        # input: (Batch, 50, 1000)  output: (Batch, 64, 1000)
        self.layer1 = nn.Sequential(
            nn.Conv1d(in_channels=num_features, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2) 
        )
        
        
        # input: (Batch, 64, 500) output: (Batch, 128, 250)
        self.layer2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        
        self.layer3 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1) # Global Average Pooling
        )
        
        # classification 
        self.fc = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # x'in shape: (Batch, Time, Features) : (32, 1000, 50)
        # CNN (Batch, Features, Time) 
        x = x.transpose(1, 2) 
        
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        
        # Flatten: (Batch, 256, 1)  (Batch, 256)
        out = out.view(out.size(0), -1)
        
        out = self.fc(out)
        return out
device = torch.device("mps" if torch.cuda.is_available() else "cpu")
#mps for macbook

num_features = 50       
num_classes = 6         
learning_rate = 0.001
num_epochs = 20


model_cnn = modelCNN(num_features, num_classes).to(device)

# Loss ve Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_cnn.parameters(), lr=learning_rate)

print("CNN training...")


for epoch in range(num_epochs):
    model_cnn.train()
    for inputs, labels in train_loader:
        # GPU
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model_cnn(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    
    if (epoch+1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
model_cnn.eval()
with torch.no_grad():
    correct = 0
    total = 0
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model_cnn(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    acc_cnn = 100 * correct / total
    print(f'\nCNN accuracy: %{acc_cnn:.2f}')