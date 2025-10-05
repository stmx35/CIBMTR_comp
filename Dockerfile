FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

# WORKDIR /app

# ロケール関連パッケージのインストール
RUN apt-get update && \
    apt-get install -y locales && \
    locale-gen ja_JP.UTF-8

# ロケールの環境変数を設定
ENV LANG ja_JP.UTF-8
ENV LANGUAGE ja_JP:ja
ENV LC_ALL ja_JP.UTF-8

# 以下任意: Python 側でも強制的に UTF-8 を使うなら
# ENV PYTHONIOENCODING utf-8

# タイムゾーンを日本に設定
RUN apt-get install -y tzdata && \
    ln -sf /usr/share/zoneinfo/Asia/Tokyo /etc/localtime && \
    echo "Asia/Tokyo" > /etc/timezone

# gitのインストール
RUN apt-get install -y git

WORKDIR /workspace

COPY . .

# RUN pip install --no-cache-dir -r requirements.txt
RUN pip install poetry
RUN poetry config virtualenvs.create false
RUN poetry install