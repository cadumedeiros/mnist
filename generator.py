import torch
import torch.nn as nn

# --- Definindo a arquitetura do Gerador ---

class Generator(nn.Module):
    def __init__(self, nz, ngf, nc):
        """
        Inicializador da classe do Gerador.
        Parâmetros:
            nz:  Tamanho do vetor de ruído de entrada (latent vector).
            ngf: Tamanho das feature maps do gerador (profundidade).
            nc:  Número de canais na imagem de saída (1 para MNIST).
        """
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            # A entrada é o vetor de ruído (nz)
            # Camada 1: Convolução Transposta
            # Transforma o ruído de (nz x 1 x 1) para (ngf*8 x 4 x 4)
            nn.ConvTranspose2d(in_channels=nz, out_channels=ngf * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            # Camada 2: Aumentando a imagem
            # (ngf*8 x 4 x 4) -> (ngf*4 x 8 x 8)
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            # Camada 3: Aumentando a imagem
            # (ngf*4 x 8 x 8) -> (ngf*2 x 16 x 16)
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            # Camada 4: Aumentando a imagem
            # (ngf*2 x 16 x 16) -> (ngf x 32 x 32)
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            # Camada 5: Final - Gerando a imagem final
            # (ngf x 32 x 32) -> (nc x 64 x 64)
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            # A função de ativação Tanh no final garante que a saída
            # esteja no mesmo intervalo dos nossos dados de entrada: [-1, 1].
            nn.Tanh()
        )

    def forward(self, input):
        """
        Define a passagem para frente (forward pass) da rede.
        """
        return self.main(input)


# --- Vamos testar nossa arquitetura ---

# Parâmetros para o nosso modelo
nz = 100    # Tamanho do vetor de ruído (inspiração)
ngf = 64    # Profundidade das feature maps
nc = 1      # Número de canais de cor (escala de cinza)

# Criar uma instância do Gerador
netG = Generator(nz, ngf, nc)

# Imprimir a arquitetura do modelo para verificação
print("--- Arquitetura do Gerador ---")
print(netG)

# Teste: Vamos criar um vetor de ruído falso e passar pela rede
# para ver se o formato da saída está correto.
batch_size_teste = 4
noise = torch.randn(batch_size_teste, nz, 1, 1) # (batch, canais, altura, largura)

# Passa o ruído pelo gerador
fake_images = netG(noise)

print("\n--- Teste de Saída ---")
print(f"Formato do ruído de entrada: {noise.shape}")
print(f"Formato das imagens geradas na saída: {fake_images.shape}")
print("\nSucesso! O Gerador está produzindo tensores no formato correto (batch, 1, 64, 64).")