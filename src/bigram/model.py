import torch.nn as nn
from torch import Tensor

class BigramModel(nn.Module):
    def __init__(self, char_nums):
        super().__init__()
        self.lookup = nn.Embedding(char_nums, char_nums)

    # i shape: (B, T)
    #
    # example: i (shape 2 × 4):
    # [ [ 47,   11,   23,    8 ],
    #   [ 55,   87,    4,   12 ] ]
    #
    # self.lookup(i)  (shape 2 × 4 × V):
    # [ [ row_47, row_11, row_23, row_8  ],
    #   [ row_55, row_87, row_4,  row_12 ] ]
    #
    def forward(self, i: Tensor) -> Tensor:
        return self.lookup(i)
