# ============================================================
# GRAPH-ENHANCED EXPLAINABLE TEMPORAL FOUNDATION NETWORK
# HTAF-Net + AFC-Net + Financial Feature Engineering
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import zscore
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.cluster import SpectralClustering, DBSCAN
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

from pykalman import KalmanFilter

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv("NAV_Data.csv")

# Expected Column:
# Date,NAV

df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

# ============================================================
# STEP 1 : PREPROCESSING
# ============================================================

df['NAV'] = df['NAV'].interpolate(method='linear')

kf = KalmanFilter(initial_state_mean=df['NAV'].iloc[0])
state_means,_ = kf.smooth(df['NAV'].values)
df['NAV'] = state_means.flatten()

z_scores = np.abs(zscore(df['NAV']))
df = df[z_scores < 3]

iso = IsolationForest(contamination=0.02,random_state=42)
pred = iso.fit_predict(df[['NAV']])

df = df[pred==1]

df['Log_Return'] = np.log(df['NAV']/df['NAV'].shift(1))

scaler = RobustScaler()
df['Scaled_NAV'] = scaler.fit_transform(df[['NAV']])

# ============================================================
# STEP 2 : FEATURE ENGINEERING
# ============================================================

df['MA7'] = df['NAV'].rolling(7).mean()
df['MA30'] = df['NAV'].rolling(30).mean()
df['MA90'] = df['NAV'].rolling(90).mean()

df['Volatility'] = df['Log_Return'].rolling(30).std()

df['ROC'] = (
    (df['NAV']-df['NAV'].shift(10))
    /
    df['NAV'].shift(10)
)

for i in range(1,11):
    df[f'Lag_{i}'] = df['NAV'].shift(i)

rolling_max = df['NAV'].cummax()

df['Drawdown'] = (
    (df['NAV']-rolling_max)
    /
    rolling_max
)

df['Sharpe_Proxy'] = (
    df['Log_Return']
    /
    (df['Volatility']+1e-8)
)

def trend_slope(x):

    x = np.array(x)

    n=len(x)

    t=np.arange(n)

    slope=np.polyfit(t,x,1)[0]

    return slope

df['TrendSlope'] = (
    df['NAV']
    .rolling(30)
    .apply(trend_slope)
)

df.dropna(inplace=True)

# ============================================================
# STEP 3 : AFC-NET
# Spectral Clustering + DBSCAN
# ============================================================

cluster_features = [
    'MA7',
    'MA30',
    'MA90',
    'Volatility',
    'ROC',
    'Drawdown',
    'Sharpe_Proxy',
    'TrendSlope'
]

spectral = SpectralClustering(
    n_clusters=3,
    affinity='nearest_neighbors',
    random_state=42
)

spectral_labels = spectral.fit_predict(
    df[cluster_features]
)

dbscan = DBSCAN(
    eps=0.5,
    min_samples=10
)

db_labels = dbscan.fit_predict(
    df[cluster_features]
)

df['AFC_Label'] = spectral_labels

# ============================================================
# STEP 4 : PREPARE HTAF INPUT
# ============================================================

feature_columns = [
    'Scaled_NAV',
    'MA7',
    'MA30',
    'MA90',
    'Volatility',
    'ROC',
    'Drawdown',
    'Sharpe_Proxy',
    'TrendSlope',
    'AFC_Label'
]

data = df[feature_columns].values

SEQ_LEN = 30

X=[]
Y=[]

for i in range(len(data)-SEQ_LEN-30):

    X.append(data[i:i+SEQ_LEN])

    Y.append([
        df['NAV'].iloc[i+SEQ_LEN],
        df['NAV'].iloc[i+SEQ_LEN+6],
        df['NAV'].iloc[i+SEQ_LEN+29]
    ])

X=np.array(X)
Y=np.array(Y)

X_train,X_test,Y_train,Y_test = train_test_split(
    X,Y,
    test_size=0.2,
    random_state=42
)

X_train=torch.tensor(X_train,dtype=torch.float32)
Y_train=torch.tensor(Y_train,dtype=torch.float32)

X_test=torch.tensor(X_test,dtype=torch.float32)
Y_test=torch.tensor(Y_test,dtype=torch.float32)

# ============================================================
# HTAF-NET
# ============================================================

class HTAFNet(nn.Module):

    def __init__(self,input_dim):

        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim,64,3,padding=1),
            nn.ReLU(),
            nn.Conv1d(64,128,3,padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=2,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=input_dim,
                nhead=2,
                batch_first=True
            ),
            num_layers=2
        )

        self.mobile_fc = nn.Linear(input_dim,128)

        self.efficient_fc = nn.Linear(input_dim,128)

        self.fusion = nn.Linear(
            128*3,
            128
        )

        self.output = nn.Linear(
            128,
            3
        )

    def forward(self,x):

        cnn_input = x.permute(0,2,1)

        cnn_feat = self.cnn(cnn_input)

        cnn_feat = cnn_feat.squeeze(-1)

        attn_out,_ = self.attention(x,x,x)

        mobile_feat = attn_out.mean(1)

        mobile_feat = self.mobile_fc(
            mobile_feat
        )

        trans_out = self.transformer(x)

        eff_feat = trans_out.mean(1)

        eff_feat = self.efficient_fc(
            eff_feat
        )

        fused = torch.cat(
            [
                cnn_feat,
                mobile_feat,
                eff_feat
            ],
            dim=1
        )

        fused = torch.relu(
            self.fusion(fused)
        )

        output = self.output(fused)

        return output

# ============================================================
# TRAINING
# ============================================================

model = HTAFNet(
    input_dim=len(feature_columns)
)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 100

for epoch in range(epochs):

    model.train()

    optimizer.zero_grad()

    pred = model(X_train)

    loss = criterion(
        pred,
        Y_train
    )

    loss.backward()

    optimizer.step()

    if (epoch+1)%10==0:

        print(
            f"Epoch {epoch+1}/{epochs} "
            f"Loss={loss.item():.6f}"
        )

# ============================================================
# TESTING
# ============================================================

model.eval()

with torch.no_grad():

    predictions = model(X_test)

predictions = predictions.numpy()
actuals = Y_test.numpy()

mae = mean_absolute_error(
    actuals,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        actuals,
        predictions
    )
)

mape = np.mean(
    np.abs(
        (actuals-predictions)
        /
        actuals
    )
)*100

print("\n==============================")
print("HTAF-NET RESULTS")
print("==============================")
print("MAE  :",mae)
print("RMSE :",rmse)
print("MAPE :",mape)

# ============================================================
# FORECAST OUTPUTS
# ============================================================

print("\nSample Forecast")

for i in range(5):

    print("\nActual :",actuals[i])

    print("Predicted :",predictions[i])

# ============================================================
# END OF PROPOSED MODEL
# ============================================================