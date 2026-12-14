# Week 06: Review Data and build the baseline of CNN

This week I learned:
- how to reuse four modulation signal generators, build separate training and validation datasets across multiple SNR levels, and verify the input and output shapes of a baseline CNN.
- how Conv1d uses channels, kernel size, stride, and padding to extract local I/Q features, and how pooling and normalization affect the shapes of intermediate tensors.
- how RNNs process I/Q sequences over time, how hidden states carry information, and how GRU and LSTM gates help address vanishing gradients.
- how temporal attention assigns Softmax weights to CNN features at different time positions and combines them into a weighted summary.
- how to combine a CNN with temporal attention to extract local I/Q features, weight time positions, and produce four-class classification logits.


## Files
- dataset.py and model_cnn.py and run_batch.py:build labeled I/Q datasets, define a four-class CNN baseline, and verify the shapes of one batch and its output.
- model_cnn_Conv1d.py and check_shapes.py:add convolution, batch normalization, and pooling layers, and print the tensor shape after each layer.
- rnn_demo.py: convert I/Q tensors to sequence format and compare the output and hidden-state shapes of RNN, GRU, and LSTM.
- attention.py: score CNN features across time, compute attention weights, and produce a weighted feature summary.
- model_cnn_attention.py: connect convolutional feature extraction, temporal attention, and a linear classifier, then verify output shapes and that attention weights sum to one.
