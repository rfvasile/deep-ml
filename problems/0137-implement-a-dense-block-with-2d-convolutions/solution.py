import numpy as np


def relu(X: np.ndarray):
    return np.where(X > 0, X, 0)


def dense_net_block(input_data: np.ndarray, num_layers, growth_rate, kernels, kernel_size=(3, 3)):
    assert kernel_size[0] % 2 == 1
    assert kernel_size[1] % 2 == 1
    K_height = kernel_size[0]
    K_width = kernel_size[1]
    N, H, W, C = input_data.shape

    H_pad = (K_height - 1) // 2
    W_pad = (K_width - 1) // 2
    distil = 1
    stride = 1

    out_height = (H + 2 * H_pad - distil * (K_height - 1) - 1) // stride + 1
    out_width = (W + 2 * W_pad - distil * (K_width - 1) - 1) // stride + 1

    input_data = input_data.transpose((0, 3, 1, 2))

    running_tensor = input_data
    for layer in range(num_layers):
        in_channels = C + layer * growth_rate
        expected_shape = (K_height, K_width, in_channels, growth_rate)
        if kernels[layer].shape != expected_shape:
            raise ValueError("Unexpected kernel shape")

        activations = relu(running_tensor)

        # Convolution
        padded = np.pad(
            activations, pad_width=((0, 0), (0, 0), (H_pad, H_pad), (W_pad, W_pad)), mode="constant", constant_values=0
        )
        layer_output = np.zeros((N, growth_rate, out_height, out_width))
        for batch in range(N):
            for out_ch in range(growth_rate):
                for in_ch in range(in_channels):
                    for row in range(out_height):
                        for col in range(out_width):
                            window = padded[batch, in_ch, row : row + K_height, col : col + K_width]
                            layer_output[batch, out_ch, row, col] += (
                                window * kernels[layer][:, :, in_ch, out_ch]
                            ).sum()

        # Merging
        running_tensor = np.concat((running_tensor, layer_output), axis=1)
        assert running_tensor.shape[1] == C + (layer + 1) * growth_rate

    assert running_tensor.shape == (N, C + num_layers * growth_rate, H, W)
    return running_tensor.transpose((0, 2, 3, 1))
