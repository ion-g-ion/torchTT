"""
Implements a basic TT layer for constructing deep TT networks.

"""
import torch as tn
import torch.nn as nn
import torchtt 
import opt_einsum as oe
from ._aux_ops import dense_matvec
from .errors import *


# The transformations moved to torchtt.functional.transforms; they stay available from here.
from .functional.transforms import (Transform, AffineTransform, Rank1Shear, TriangularShear, TriangularPolyShear,
                                    PlaneShear, SinhArcsinhWarp, ComposedTransform)


class TTDensityLayer(nn.Module):
    r"""
    A TT Density Layer evaluating :math:`p(x) = p_{\mathrm{ref}}(T(x)) \, |\det J_T(x)|`.
    """
    def __init__(self, N, R, basis, transform=None, dtype=tn.float32):
        super().__init__()
        if R[0] != 1 or R[-1] != 1 and len(R) != len(N)+1:
            raise InvalidArguments("The rank and the number of modes do not match.")
        if len(basis) != len(N):
            raise InvalidArguments("The number of bases must match the number of modes.")
        for i, (n, b) in enumerate(zip(N, basis)):
            if n != b.n:
                raise InvalidArguments(f"Mode size N[{i}]={n} does not match basis dimension {b.n}")

        self.dim = len(N)
        self.N = N
        self.R = R
        self.transform = transform
        self.dtype = dtype
        
        self.basis = nn.ModuleList(basis)
        for i, b in enumerate(basis):
            self.register_buffer(f'integration_weight_{i}', b.integration_weights().to(self.dtype))

    @property
    def integration_weights(self):
        return [getattr(self, f'integration_weight_{i}') for i in range(self.dim)]

    @property
    def _tt_params_size(self):
        return sum(self.N[i]*self.R[i]*self.R[i+1] for i in range(self.dim))

    def input_requirement(self):
        total = self._tt_params_size
        if self.transform is not None:
            total += self.transform.input_requirement()
        return total

    # Backward compatibility
    input_requireemnt = input_requirement

    def marginalize(self, tts, x, keep_indices):
        pass
    
    def get_tt(self, tts):
        batch_shape = tts.shape[:-1]
        tts_flat = tts.reshape(-1, tts.shape[-1])
        tt_list = []
        for batch_idx in range(tts_flat.shape[0]):
            cores = []
            sofar = 0
            for i in range(self.dim):
                core_size = self.N[i] * self.R[i] * self.R[i+1]
                core_flat = tts_flat[batch_idx, sofar:sofar+core_size]
                core = core_flat.view(self.R[i], self.N[i], self.R[i+1])
                cores.append(core)
                sofar += core_size
            tt_list.append(torchtt.TT(cores))
        return tt_list

    def forward(self, tts, x):
        if not isinstance(x, tn.Tensor):
            x = tn.tensor(x, dtype=self.dtype, device=tts.device)
        else:
            x = x.to(dtype=self.dtype)
             
        if tts.shape[-1] != self.input_requirement():
            raise InvalidArguments("The shape of the tensor does not match the input requirement.")
        if self.dim != x.shape[-1]:
            raise InvalidArguments("The dimension of the tensor does not match the dimension of the input.")
        
        sofar = 0
        cores = []
        for i in range(self.dim):
            core_size = self.N[i]*self.R[i]*self.R[i+1]
            cores.append(tts[..., sofar:sofar+core_size].view(*tts.shape[:-1], self.R[i], self.N[i], self.R[i+1]).to(self.dtype))
            sofar += core_size
        
        det_jac = 1.0
        if self.transform is not None:
            transform_params = tts[..., sofar:]
            x, det_jac = self.transform(x, transform_params)

        Bevals = [self.basis[i](x[..., i]).to(self.dtype) for i in range(self.dim)]
        
        denominator = oe.contract("n,...nb,...nd->...bd", self.integration_weights[0], cores[0][...,0,:,:], cores[0][...,0,:,:])
        for i in range(1, self.dim):
            denominator = oe.contract("...ab,n,...anc,...bne->...ce", denominator, self.integration_weights[i], cores[i], cores[i])
        
        nominator = oe.contract("n...,...nb,...nd->...bd", Bevals[0], cores[0][...,0,:,:], cores[0][...,0,:,:])
        for i in range(1, self.dim):
            nominator = oe.contract("...ab,n...,...anc,...bne->...ce", nominator, Bevals[i], cores[i], cores[i])
        
        pdf_eval = nominator[..., 0, 0] / denominator[..., 0, 0]
        if isinstance(det_jac, tn.Tensor) or det_jac != 1.0:
            pdf_eval = pdf_eval * det_jac

        return pdf_eval

class LinearLayerTT(nn.Module):
    """
    Basic class for TT layers. See `Tensorizing Neural Networks <https://arxiv.org/abs/1509.06569>`_ for a detailed description.
    It can be used similarily to any layer from `torch.nn`.
    The output of the layer is :math:`\\mathcal{LTT}(\\mathsf{x}) =\\mathsf{Wx}+\\mathsf{b}`, where the tensor operator :math:`\\mathsf{W}` is represented in the TT format (with a fixed prescribed rank).

    """
    def __init__(self, size_in, size_out, rank, dtype = tn.float32, initializer = 'He'):
        """
        The constructor of the TT layer class takes as arguments the input shape and the output shape for the layer, the rank as well as the dtype and the initializer.
        
        Possible initializers are:
        
         * ``'He'`` for He Normal (He-et-al) initialization.
         * ``'Glo'`` for Glorot initialization.
            
        Args:
            size_in (list[int]): the size of the input tensor.
            size_out (list[int]): the size of the output tensor.
            rank (list[int]): the rank of the tensor operator.
            dtype (torch.dtype, optional): the dtype of the layer. Defaults to torch.float32.
            initializer (str, optional): the initializer for the weights and biases. Defaults to 'He'.
            
        Raises:
            InvalidArguments: Initializer not defined. Possible choices are 'He' and 'Glo'.
        """
        super().__init__()
        self.size_in, self.size_out, self.rank = size_in, size_out, rank
        if initializer=='He':
            t = torchtt.randn([(s2,s1) for s1,s2 in zip(size_in,size_out)], rank, dtype=dtype, var = 2/tn.prod(tn.tensor([s1 for s1 in size_in])))
            self.cores = nn.ParameterList([nn.Parameter(c) for c in t.cores])
            #bias
            bias = tn.zeros(size_out, dtype = dtype) 
            self.bias = nn.Parameter(bias)
        elif initializer=='Glo':
            t = torchtt.randn([(s2,s1) for s1,s2 in zip(size_in,size_out)], rank, dtype=dtype, var = 1/(tn.prod(tn.tensor([s1 for s1 in size_in]))+tn.prod(tn.tensor([s1 for s1 in size_out]))) )
            self.cores = nn.ParameterList([nn.Parameter(c) for c in t.cores])
            #bias
            bias = tn.zeros(size_out, dtype = dtype) 
            self.bias = nn.Parameter(bias)
        else:
            raise InvalidArguments('Initializer not defined. Possible choices are \'He\' and \'Glo\'.')

    @tn.jit.export 
    def forward(self, x):
        """
        Computes the output of the layer for the given input. 
        
        Supports trailing dimensiond broadcasting. If the input of the layer is set to ``[M1,...,Md]`` and a tensor od shape ``[...,M1,...,Md]`` is provided then the multiplication is performed along the last d dimensions.

        Args:
            x (torch.tensor): input of the layer.

        Returns:
            torch.tensor: output of the layer.
        """
        
        result = tn.unsqueeze(x,-1)

        d = len(self.size_in)
        D = len(x.shape)

        for c in self.cores:
            result = tn.tensordot(result,c,([D-d,-1],[2,0]))
        result = tn.squeeze(result,-1)

        return result+self.bias


class CompressedTTLayer(nn.Module):
    """
    A Tensor Train (TT) neural network layer that operates directly on TT objects and applies nonlinear activation between TT cores during multiplication.
    
    This layer is inspired by nonlinear tensor-train formats for deep neural networks :cite:p:`wang2021nonlinear`. Instead of computing the full dense tensor, it performs a fast matrix-vector-like multiplication of the layer's TT-matrix (TTM) weights with the input TT object. The layer natively applies a nonlinear activation and an optional bias to the intermediate core representations during the contraction sweep. The intermediate representations are orthogonalized and truncated to maintain the compression, ensuring the output TT object's ranks are strictly bounded by ``R_output``.
    """
    def __init__(self, N_in, N_out, R_layer, R_output, activation=tn.relu, bias=True, dtype=tn.float32):
        """
        Initialize the CompressedTTLayer.
        
        Args:
            N_in (list[int]): Mode sizes for the input dimensions.
            N_out (list[int]): Mode sizes for the output dimensions.
            R_layer (list[int]): TT ranks of the layer's TT-matrix (TTM) weight operator (length ``len(N_in)+1``).
            R_output (list[int]): TT ranks of the output tensor (length ``len(N_out)+1``). Must satisfy ``R_output[0] == R_output[-1] == 1``. Each entry ``R_output[k]`` bounds the rank at the k-th bond of the output TT, giving per-bond control over the compression.
            activation (callable, optional): The nonlinear activation function to apply between cores during multiplication. Defaults to ``torch.relu``.
            bias (bool, optional): If True, a trainable per-mode bias is added to the intermediate core representations. Defaults to True.
            dtype (torch.dtype, optional): Data type for the layer's weights. Defaults to ``torch.float32``.
        
        Raises:
            InvalidArguments: If ``R_output`` does not have the correct length or boundary conditions.
        """
        super().__init__()
        d = len(N_in)
        if len(R_output) != d + 1:
            raise InvalidArguments(f"R_output must have length {d+1} (len(N_in)+1), got {len(R_output)}.")
        if R_output[0] != 1 or R_output[-1] != 1:
            raise InvalidArguments("R_output[0] and R_output[-1] must be 1.")
        
        self.size_in = N_in
        self.size_out = N_out
        self.rank = R_layer
        self.R_output = list(R_output)
        self.activation = activation
        self.dtype = dtype

        t = torchtt.randn([(s2, s1) for s1, s2 in zip(N_in, N_out)], R_layer, dtype=dtype, var=2/tn.prod(tn.tensor([s1 for s1 in N_in])))
        self.cores = nn.ParameterList([nn.Parameter(c) for c in t.cores])
        
        if bias:
            b_cores = []
            for i in range(len(N_out)):
                b_cores.append(nn.Parameter(tn.zeros(1, N_out[i], 1, dtype=dtype)))
            self.bias = nn.ParameterList(b_cores)
        else:
            self.register_parameter('bias', None)

    def forward(self, x):
        """
        Forward pass for the CompressedTTLayer.
        
        Computes the operation by multiplying the input TT with the layer's TT-matrix (TTM) weights using a right-to-left sweep. 
        During this sweep, the intermediate bias is added and the activation is applied to the core before 
        the core is orthogonalized and truncated (using a singular value decomposition, SVD) to strictly enforce the per-bond rank limits 
        given by ``R_output``.

        Args:
            x (torchtt.TT): The input Tensor Train object.
            
        Returns:
            torchtt.TT: The output Tensor Train object representing the nonlinearly compressed forward pass, with ranks bounded by ``R_output``.
        """
        d = len(self.size_in)
        from ._fast_mult import swap_cores
        
        # The swaps move processed modes into the original output order.
        cores = [tn.permute(c, [2, 1, 0]) for c in x.cores[::-1]]
        for i in range(d):
            cores[0] = oe.contract("mabk,kbn->man", self.cores[d-i-1], cores[0])
            
            if self.bias is not None:
                cores[0] = cores[0] + self.bias[d-i-1]
                
            if self.activation is not None:
                cores[0] = self.activation(cores[0])
                
            if i != d-1:
                for j in range(i, -1, -1):
                    bond_idx = j + 1
                    cores[j], cores[j+1] = swap_cores(cores[j], cores[j+1], 0.0, self.R_output[bond_idx])
                    
        
        return torchtt.TT(cores)
