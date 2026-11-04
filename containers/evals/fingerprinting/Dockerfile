FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

LABEL org.opencontainers.image.title="Fingerprinting Evaluator" \
      org.opencontainers.image.description="Evaluates Dataset Inference fingerprinting with MinGD features, self-calibrated on the final pipeline model" \
      org.opencontainers.image.vendor="Landseer Project" \
      org.opencontainers.image.source="https://github.com/landseer-project/landseer" \
      org.opencontainers.image.base.name="pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime" \
      org.landseer.schema="1" \
      org.landseer.type="evaluator" \
      org.landseer.name="fingerprinting" \
      org.landseer.datasets="cifar10,celeba" \
      org.landseer.modality="image" \
      org.landseer.framework="pytorch==2.1.0" \
      org.landseer.python="3.10" \
      org.landseer.accelerator="cuda" \
      org.landseer.cuda="11.8" \
      org.landseer.metrics="fingerprinting,fingerprinting_effect,fingerprinting_evidence" \
      org.landseer.defense_types="fingerprinting" \
      org.landseer.dependencies="numpy==1.24.0,scipy==1.10.1,scikit-learn==1.3.0"

WORKDIR /app

RUN pip install --no-cache-dir \
    numpy==1.24.0 \
    scipy==1.10.1 \
    scikit-learn==1.3.0

# Defaults baked into the image; nothing needs to be passed at run time.
# Normalization and the t-test sample count (FINGERPRINTING_PVAL_SAMPLES:
# cifar10 50, celeba 1000) are chosen from LANDSEER_DATASET in evaluate.py, so
# FINGERPRINTING_PVAL_SAMPLES is deliberately not set here. Setting it overrides.
ENV FINGERPRINTING_SPLIT_INDEX=500 \
    FINGERPRINTING_NUM_ITER=500 \
    FINGERPRINTING_BATCH_SIZE=100 \
    FINGERPRINTING_SEED=0 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8

COPY common/model_loader.py ./model_loader.py
COPY fingerprinting/fingerprinting.py ./fingerprinting.py
COPY fingerprinting/evaluate.py ./evaluate.py

ENTRYPOINT ["python", "evaluate.py"]




# FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# LABEL org.opencontainers.image.title="Fingerprinting Evaluator" \
#       org.opencontainers.image.description="Evaluates Dataset Inference fingerprinting using MinGD boundary-distance features" \
#       org.opencontainers.image.vendor="Landseer Project" \
#       org.opencontainers.image.source="https://github.com/landseer-project/landseer" \
#       org.opencontainers.image.base.name="pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime" \
#       org.landseer.schema="1" \
#       org.landseer.type="evaluator" \
#       org.landseer.name="fingerprinting" \
#       org.landseer.datasets="cifar10,celeba" \
#       org.landseer.modality="image" \
#       org.landseer.framework="pytorch==2.1.0" \
#       org.landseer.python="3.10" \
#       org.landseer.accelerator="cuda" \
#       org.landseer.cuda="11.8" \
#       org.landseer.metrics="fingerprinting,fingerprinting_effect,fingerprinting_evidence" \
#       org.landseer.required_artifacts="fingerprinting" \
#       org.landseer.defense_types="fingerprinting" \
#       org.landseer.dependencies="numpy==1.24.0,scipy==1.10.1,scikit-learn==1.3.0"

# WORKDIR /app

# RUN pip install --no-cache-dir \
#     numpy==1.24.0 \
#     scipy==1.10.1 \
#     scikit-learn==1.3.0

# COPY common/model_loader.py ./model_loader.py
# COPY fingerprinting/fingerprinting.py ./fingerprinting.py
# COPY fingerprinting/evaluate.py ./evaluate.py

# ENTRYPOINT ["python", "evaluate.py"]




