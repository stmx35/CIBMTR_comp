import functools

import numpy as np
import torch
import torch.nn as nn
import torch_geometric.nn as pyg_nn  #Why not: GraphSageに利用
from sklearn.neighbors import NearestNeighbors  #How: k近傍グラフ作成用


class CatEmbeddings(nn.Module):
    """
    Embedding module for the categorical dataframe.
    """
    def __init__(
        self,
        projection_dim: int,
        categorical_cardinality: list[int],
        embedding_dim: int
    ):
        """
        projection_dim: The dimension of the final output after projecting the concatenated embeddings into a lower-dimensional space.
        categorical_cardinality: A list where each element represents the number of unique categories (cardinality) in each categorical feature.
        embedding_dim: The size of the embedding space for each categorical feature.
        self.embeddings: list of embedding layers for each categorical feature.
        self.projection: sequential neural network that goes from the embedding to the output projection dimension with GELU activation.
        """
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinality, embedding_dim)
            for cardinality in categorical_cardinality
        ])
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim * len(categorical_cardinality), projection_dim),
            nn.GELU(),
            nn.Linear(projection_dim, projection_dim)
        )

    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        """
        Apply the projection on concatened embeddings that contains all categorical features.
        """
        x_cat_list: list[torch.Tensor] = [embedding(x_cat[:, i]) for i, embedding in enumerate(self.embeddings)]
        x_cat_tensor = torch.cat(x_cat_list, dim=1)
        result = self.projection(x_cat_tensor)
        return torch.tensor(result) if not isinstance(result, torch.Tensor) else result



def calc_knn_edge_index(features: torch.Tensor, k: int=5) -> torch.Tensor:
    """
    How: 与えられた特徴量からk近傍グラフのエッジインデックスを作成する関数
    Args:
        features: ノードごとの特徴量
        k: 各ノードの近傍数
    """
    k = min(k, features.shape[0] - 1)
    num_nodes: int = features.shape[0]
    features_np: np.ndarray = features.detach().cpu().numpy()
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(features_np)
    distances, indices = nbrs.kneighbors(features_np)

    sources: list[int] = []
    targets: list[int] = []
    for i in range(num_nodes):
        for j in indices[i][1:]:
            sources.append(i)
            targets.append(j)
    edge_index: torch.Tensor = torch.tensor([sources, targets], dtype=torch.long)
    return edge_index.cuda()


@functools.lru_cache
def combinations(N: int) -> torch.Tensor:
    """
    calculates all possible 2-combinations (pairs) of a tensor of indices from 0 to N-1,
    and caches the result using functools.lru_cache for optimization
    """
    ind = torch.arange(N)
    comb = torch.combinations(ind, r=2)
    return comb.cuda()


def calc_edge_index(data: torch.Tensor, race_index: int) -> torch.Tensor:
    """
    How: 与えられた特徴量からk近傍グラフのエッジインデックスを作成する関数
    Args:
        features: ノードごとの特徴量
        k: 各ノードの近傍数
    """
    races = torch.unique(data[:, race_index])
    all_edge_index = np.array([], dtype=np.int32).reshape((0, 2))
    for race in races:
        bool_ind = data[:, race_index] == race

        ind = torch.nonzero(bool_ind).squeeze()
        # 同じバッチ内に1つしかない場合はスキップ、test時に発生する
        if torch.numel(ind) == 1:
            continue
        else:
            comb = torch.combinations(ind, r=2).cpu().numpy()
            edges_source = [e[0] for e in comb]
            edges_target = [e[1] for e in comb]
            race_edges = np.column_stack([edges_source, edges_target])
            all_edge_index = np.vstack([all_edge_index, race_edges])
    # 組み合わせがない場合はrace関係なく全組み合わせ取得
    if len(all_edge_index) == 0:
        ind = torch.arange(len(data))
        comb = torch.combinations(ind, r=2).cpu().numpy()
        edges_source = [e[0] for e in comb]
        edges_target = [e[1] for e in comb]
    return torch.tensor(all_edge_index, dtype=torch.long).t().contiguous().cuda()

class ChannelAttention(nn.Module):
    def __init__(self, input_dim: int, act: type[nn.Module] = nn.ReLU, reduction: int = 8) -> None:
        super().__init__()
        self.linear1 = nn.Linear(input_dim, int(input_dim / reduction))
        self.linear2 = nn.Linear(int(input_dim / reduction), input_dim)
        self.sigmoid = nn.Sigmoid()
        self.act = act(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tmp = self.act(self.linear1(x))
        tmp = self.linear2(tmp)
        tmp = self.sigmoid(tmp)
        result = tmp * x
        return torch.tensor(result) if not isinstance(result, torch.Tensor) else result


class InstanceNorm1d(nn.InstanceNorm1d):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.swapaxes(1, 2)
        x = super().forward(x)
        return x.swapaxes(1, 2)


class CrossConfigAttention(nn.Module):
    def __init__(
        self,
    ) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x of shape (nb_configs, nb_nodes, nb_features)
        scores = (x / self.temperature).softmax(dim=0)
        x = x * scores
        return x


class GraphSAGEBLock(nn.Module):
    def __init__(
            self,
            input_dim: int,
            hidden_dim: int,
            dropout: float = 0
        ):
        """
        How: GraphSAGEのブロッククラス
        Args:
            in_channels: 入力次元数
            out_channels: 出力次元数
        """
        super().__init__()
        self.conv1 = pyg_nn.SAGEConv(input_dim, hidden_dim)
        self.conv2 = pyg_nn.SAGEConv(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = self.relu(x)
        # x = self.drop(x)
        x = self.conv2(x, edge_index)
        x = self.relu(x)
        return torch.tensor(x) if not isinstance(x, torch.Tensor) else x

class GraphSAGE(nn.Module):
    def __init__(
        self,
        continuous_dim: int,
        categorical_cardinality: list[int],
        embedding_dim: int,
        projection_dim: int,
        hidden_dim: int,
        dropout: float = 0
    ):
        """
        How: GraphSAGEのモデルクラス
        Args:
            in_channels: 入力次元数
            out_channels: 出力次元数
        """
        super().__init__()
        self.embeddings = CatEmbeddings(projection_dim, categorical_cardinality, embedding_dim)
        self.conv1 = pyg_nn.SAGEConv(projection_dim + continuous_dim, hidden_dim)
        self.conv2 = pyg_nn.SAGEConv(hidden_dim, hidden_dim)
        self.conv3 = pyg_nn.SAGEConv(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()

        self.conv2_1 = pyg_nn.SAGEConv(hidden_dim, hidden_dim)
        self.conv2_2 = pyg_nn.SAGEConv(hidden_dim, hidden_dim)

        self.batch_norm = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, 1)


    def forward(self, x_cat: torch.Tensor, x_cont: torch.Tensor, edge_index: torch.Tensor, dri_edge: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        How: フォワード処理
        Args:
            data: グラフデータ
        """
        x = self.embeddings(x_cat)
        x = torch.cat([x, x_cont], dim=1)
        x = self.conv1(x, edge_index)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = self.relu(x)


        x = self.batch_norm(x)
        x = self.dropout3(x)
        return self.out(x), x
