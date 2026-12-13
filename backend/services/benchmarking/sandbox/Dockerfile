FROM python:3.12-slim
RUN python -m pip install --no-cache-dir numpy==2.2.6 psutil==7.0.0 tqdm==4.67.1 datasets==3.6.0 wget==3.2 tempdir==0.7.1 appdirs==1.4.4 termcolor==3.2.0 && python -m pip install --no-cache-dir --no-deps evalplus==0.3.1
ADD https://codeload.github.com/LiveCodeBench/LiveCodeBench/tar.gz/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24 /tmp/lcb.tar.gz
RUN mkdir /opt/lcb && tar -xzf /tmp/lcb.tar.gz -C /opt/lcb --strip-components=1 && rm /tmp/lcb.tar.gz
COPY grade.py /opt/grade.py
ENV PYTHONPATH=/opt/lcb
ENV HOME=/tmp
ENV HF_HOME=/tmp/hf
ENTRYPOINT ["python", "/opt/grade.py"]
