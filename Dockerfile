FROM python:3.9-slim

WORKDIR /app

COPY minimal_requirements.txt .
RUN pip install --no-cache-dir -r minimal_requirements.txt

COPY . .

EXPOSE 3001

CMD ["python", "app/run.py"]