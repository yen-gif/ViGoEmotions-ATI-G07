- seed: 42
- device: CPU
- python: 3.12.14
- numpy: 2.3.5
- scipy: 1.17.0
- sklearn: 1.8.0
- pandas: 2.2.3
- platform: Linux-6.18.57-x86_64-with-glibc2.41
- test_inference_seconds: 0.7184664569999768
- trainable_parameters: 927388
- train_seconds: 163.84060522900018

Both final CPU arms used the same Python and library versions, one BLAS thread, seed 42 and the NumPy/SciPy recurrent implementation. The timing above refers to RQ1. Per-epoch times for each arm appear under its training/history.csv. Matplotlib 3.10.8 generated the figures. threadpoolctl 3.6.0 controlled thread counts.

The original midterm ran on a Tesla T4, CUDA 13.0, PyTorch 2.11.0+cu130, Python 3.13.16, transformers 5.22.0 and scikit-learn 1.6.1. Midterm versions and run-specific settings are preserved in midterm/ViGoEmotions_KetQua_Midterm.zip under results/739b7b8b8358_c3a3d9017722/. These describe a different fit. The ViSoBERT extension used uitnlp/visobert at revision 196a62afad9cbe4f52a54aabad828b13f0eec59a. The archived seed 43/44 environments report Tesla T4, CUDA 13.0, Python 3.13.16, PyTorch 2.14.1+cu130 and transformers 4.57.3. Recorded epochs and times are in extensions/metadata/ViGoEmotions_3Seeds_Results.zip. The graph and compact controls used seeds 42, 43, 44 with the CPU stack specified in requirements.txt. The RQ4 perturbations are deterministic.
