ARG AIRFLOW_VERSION=3.3.1
FROM apache/airflow:${AIRFLOW_VERSION}

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

USER airflow

COPY requirements/airflow/requirements.txt /tmp/requirements.txt
RUN python -m venv --system-site-packages /home/airflow/ml-venv \
 && /home/airflow/ml-venv/bin/pip install --no-cache-dir --upgrade pip \
 && /home/airflow/ml-venv/bin/pip install --no-cache-dir torch torchvision \
 && /home/airflow/ml-venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt

ENV PATH=/home/airflow/ml-venv/bin:$PATH \
    PYTHONPATH=/opt/project \
    VIRTUAL_ENV=/home/airflow/ml-venv
WORKDIR /opt/airflow
