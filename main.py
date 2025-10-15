import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

print("Iniciando o script de preparação de dados...")

# 1. Definir as transformações para as imagens
#    - Redimensionar para 64x64 pixels (um bom tamanho para DCGANs)
#    - Converter a imagem para um Tensor PyTorch
#    - Normalizar os pixels para o intervalo [-1, 1], que ajuda no treinamento da GAN
transform = transforms.Compose([
    transforms.Resize(64),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)) # Mapeia pixels de [0, 1] para [-1, 1]
])

# 2. Baixar e carregar o dataset de treino (MNIST)
#    O PyTorch cuida do download para você na primeira vez que rodar.
try:
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    print("Dataset MNIST carregado com sucesso!")
except Exception as e:
    print(f"Ocorreu um erro ao baixar/carregar o dataset: {e}")
    exit()


# 3. Criar o DataLoader
#    Ele agrupa os dados em lotes (batches) para o treinamento.
batch_size = 128
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

# 4. Verificar e visualizar um lote de dados
print("\nVerificando um lote de dados...")
try:
    # Pega o primeiro lote do nosso 'carregador' de dados
    dataiter = iter(train_loader)
    images, labels = next(dataiter)

    print(f"-> Formato do tensor de imagens: {images.shape}")
    print(f"   (batch_size, canais_de_cor, altura, largura)")
    print(f"-> Valor mínimo de um pixel no lote: {torch.min(images):.2f}")
    print(f"-> Valor máximo de um pixel no lote: {torch.max(images):.2f}")

    # Função auxiliar para desnormalizar e mostrar as imagens
    def imshow(img_tensor):
        # Desfaz a normalização (de [-1, 1] para [0, 1])
        img_tensor = img_tensor / 2 + 0.5
        # Converte o tensor para um array NumPy para visualização
        npimg = img_tensor.numpy()
        plt.figure(figsize=(8, 8))
        # Ajusta as dimensões para o formato do Matplotlib (altura, largura, canais)
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.title("Amostra de Imagens do Dataset MNIST")
        plt.axis('off') # Remove os eixos
        plt.show()

    # Cria uma grade com as primeiras 16 imagens do lote e as exibe
    print("\nExibindo uma amostra das imagens. Feche a janela para continuar.")
    imshow(torchvision.utils.make_grid(images[:16]))

except StopIteration:
    print("Erro: O DataLoader está vazio. Verifique o dataset.")
except Exception as e:
    print(f"Ocorreu um erro na visualização: {e}")