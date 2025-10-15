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
            # Camada 1: Transforma o ruído de (nz x 1 x 1) para (ngf*8 x 4 x 4)
            nn.ConvTranspose2d(in_channels=nz, out_channels=ngf * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            # Camada 2: (ngf*8 x 4 x 4) -> (ngf*4 x 8 x 8)
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            # Camada 3: (ngf*4 x 8 x 8) -> (ngf*2 x 16 x 16)
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            # Camada 4: (ngf*2 x 16 x 16) -> (ngf x 32 x 32)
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
    

# --- Definindo a arquitetura do Discriminador ---

class Discriminator(nn.Module):
    def __init__(self, nc, ndf):
        """
        Inicializador da classe do Discriminador.
        Parâmetros:
            nc:  Número de canais na imagem de entrada (1 para MNIST).
            ndf: Tamanho das feature maps do discriminador (profundidade).
        """
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            # Entrada: (nc) x 64 x 64
            # Camada 1: (nc x 64 x 64) -> (ndf x 32 x 32)
            nn.Conv2d(in_channels=nc, out_channels=ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            # Camada 2: (ndf x 32 x 32) -> (ndf*2 x 16 x 16)
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # Camada 3: (ndf*2 x 16 x 16) -> (ndf*4 x 8 x 8)
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # Camada 4: (ndf*4 x 8 x 8) -> (ndf*8 x 4 x 4)
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            # Camada 5: Final - A decisão
            # (ndf*8 x 4 x 4) -> (1 x 1 x 1)
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            # A função Sigmoid no final espreme o valor de saída
            # para o intervalo [0, 1], representando a probabilidade.
            nn.Sigmoid()
        )

    def forward(self, input):
        """
        Define a passagem para frente (forward pass) da rede.
        """
        return self.main(input)