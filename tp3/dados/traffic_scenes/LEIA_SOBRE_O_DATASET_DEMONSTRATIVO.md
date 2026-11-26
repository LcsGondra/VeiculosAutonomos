# IMAGENS DEMONSTRATIVAS — LEIA ANTES DE USAR

Este conjunto contém 120 imagens ilustrativas SINTÉTICAS, geradas por IA e submetidas a variações de iluminação/contraste. São 24 por classe: 16 para treino, 4 para validação e 4 para teste.

As categorias são highway (rodovia), intersection (interseção), parking (estacionamento), school_zone (zona escolar) e construction (obra).

As classes highway/intersection foram recortadas de mosaicos com 20 cenas distintas por categoria. As outras três classes são variações de um número menor de imagens-base. Por isso há dependência forte entre amostras e potencial vazamento visual entre validação e teste. As métricas obtidas são APENAS demonstrações de execução do pipeline; NÃO demonstram generalização para ambientes reais, nem constituem pesquisa experimental válida.

Não use a acurácia gerada por este conjunto para concluir qual técnica é melhor no mundo real. Para o trabalho dos alunos, substitua completamente estas imagens por fotografias reais, verificando os rótulos, fontes, licenças e separação por vídeo/viagem.

As imagens reais de amostra da pasta data/amostra_udacity são separadas deste conjunto por não terem rótulos verificados nas cinco categorias. Elas não entram automaticamente no treinamento.

O arquivo data/manifesto_demo.csv documenta a origem ilustrativa e a transformação de cada imagem.
