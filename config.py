# config.py

# Parâmetros do DataLoader
BATCH_SIZE = 128
IMAGE_SIZE = 64
NUM_WORKERS = 2 # Quantos processos usar para carregar os dados

# Parâmetros da arquitetura dos modelos
NC = 1      # Número de canais de cor (1 para MNIST)
NZ = 100    # Tamanho do vetor de ruído (latent vector)
NGF = 64    # Profundidade das feature maps do Gerador
NDF = 64    # Profundidade das feature maps do Discriminador

# Parâmetros do treinamento
NUM_EPOCHS = 25   # Número de épocas de treinamento
LR = 0.0002       # Taxa de aprendizado para o Adam
BETA1 = 0.5       # Hiperparâmetro Beta1 para o Adam

# Caminhos
RESULTS_PATH = 'results' # Pasta para salvar as imagens geradas