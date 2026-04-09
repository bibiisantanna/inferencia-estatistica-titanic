import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


#CONFIGURAÇÃO DA PÁGINA

st.set_page_config(page_title="EMV — Titanic", layout="wide")

st.title("Estimação por Máxima Verossimilhança")
st.subheader("Dataset: Titanic")

#CARREGANDO OS DADOS DO DATASET TITANIC (equivalente ao data(Titanic) do R)

@st.cache_data
def carregar_dados():
    url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/Titanic.csv"
    return pd.read_csv(url)

tab = carregar_dados()

N = tab['Freq'].sum()
sucessos = tab.loc[tab['Survived'] == 'Yes', 'Freq'].sum()


#DESCRIÇÃO DO DATASET

st.markdown("---")
st.header("1. Dataset")
st.markdown("""
O conjunto de dados **Titanic** reúne informações sobre o destino dos passageiros
na viagem inaugural do navio, organizada de forma agregada.

Os dados correspondem a **2.201 indivíduos** e cruzam quatro variáveis:
classe econômica (1ª, 2ª, 3ª ou tripulação), sexo (masculino ou feminino), faixa
etária (criança ou adulto) e sobrevivência (não sobreviveu ou sobreviveu).
""")

col1, col2, col3 = st.columns(3)
col1.metric("Total de passageiros (N)", f"{N}")
col2.metric("Sobreviventes (k)", f"{sucessos}")
col3.metric("Proporção amostral", f"{sucessos/N:.4f}")


#GRÁFICOS INTERATIVOS — SOBREVIVENTES E NÃO SOBREVIVENTES

with st.expander("Ver distribuição dos passageiros"):

    tab_sim = tab[tab['Survived'] == 'Yes'].copy()
    tab_nao = tab[tab['Survived'] == 'No'].copy()

    col_g1, col_g2 = st.columns(2)

    y_max = max(tab_sim['Freq'].max(), tab_nao['Freq'].max())
    with col_g1:
        st.markdown("#### ✅ Sobreviveram")
        fig_sim = px.bar(
            tab_sim,
            x='Class',
            y='Freq',
            color='Sex',
            barmode='group',
            facet_col='Age',
            labels={'Freq': 'Quantidade', 'Class': 'Classe', 'Sex': 'Sexo'},
            color_discrete_map={'Male': 'steelblue', 'Female': 'salmon'},
            range_y=[0, y_max + 10]
        )
        fig_sim.update_layout(margin=dict(t=40, b=20))
        st.plotly_chart(fig_sim, use_container_width=True)

    with col_g2:
        st.markdown("#### ❌ Não sobreviveram")
        fig_nao = px.bar(
            tab_nao,
            x='Class',
            y='Freq',
            color='Sex',
            barmode='group',
            facet_col='Age',
            labels={'Freq': 'Quantidade', 'Class': 'Classe', 'Sex': 'Sexo'},
            color_discrete_map={'Male': 'steelblue', 'Female': 'salmon'},
        )
        fig_nao.update_layout(margin=dict(t=40, b=20))
        st.plotly_chart(fig_nao, use_container_width=True)

#MODELO PROBABILÍSTICO

st.markdown("---")
st.header("2. Modelo Probabilístico")

st.markdown(r"""
**Variável em estudo:** sobrevivência de cada passageiro (sim/não).

**Modelo:** $X \sim \text{Binomial}(N,\, \theta)$, onde $\theta$ é a probabilidade de sobrevivência.
""")

st.markdown("#### De onde vem a log-verossimilhança?")
st.markdown(r"""
A probabilidade de observar exatamente $k$ sucessos em $N$ tentativas é dada pela distribuição Binomial:

$$P(X = k) = \binom{N}{k} \theta^k (1-\theta)^{N-k}$$

Aplicamos o logaritmo para facilitar a maximização — o log transforma multiplicação em soma,
e o ponto de máximo não muda:

$$\ell(\theta) = \log\binom{N}{k} + k\cdot\log(\theta) + (N-k)\cdot\log(1-\theta)$$

O termo $\log\binom{N}{k}$ é uma constante — não depende de $\theta$, então é ignorado. A **log-verossimilhança** fica:

$$\ell(\theta) = k\cdot\log(\theta) + (N-k)\cdot\log(1-\theta)$$

onde:
- $k = 711$ → número de sobreviventes
- $N - k = 1490$ → número de não sobreviventes  
- $\theta$ → probabilidade de sobrevivência a ser estimada
""")

#Estimador de Máxima Verossimilhança (EMV)

st.markdown("#### Estimador de Máxima Verossimilhança (EMV)")
st.markdown(r"""
Para encontrar o EMV, precisamos maximizar $\ell(\theta)$ em relação a $\theta$.

**Passo 1 — Primeira derivada:**

$$\frac{d\ell}{d\theta} = \frac{k}{\theta} - \frac{N-k}{1-\theta}$$

**Passo 2 — Igualar a zero (condição de máximo):**

$$\frac{k}{\theta} - \frac{N-k}{1-\theta} = 0$$

**Passo 3 — Resolver para $\theta$:**

$$\frac{k}{\theta} = \frac{N-k}{1-\theta}$$

$$k(1-\theta) = (N-k)\theta$$

$$k - k\theta = N\theta - k\theta$$

$$k = N\theta$$

$$\boxed{\hat{\theta} = \frac{k}{N}}$$

**Passo 4 — Confirmar que é máximo (segunda derivada):**

$$\frac{d^2\ell}{d\theta^2} = -\frac{k}{\theta^2} - \frac{N-k}{(1-\theta)^2} < 0$$

Como a segunda derivada é sempre **negativa**, a função é côncava e o ponto encontrado
é de fato um **máximo** — não um mínimo ou ponto de sela.

**Conclusão:** O EMV coincide com a proporção amostral:

$$\hat{\theta} = \frac{k}{N} = \frac{711}{2201} \approx 0{,}3230$$

Isso confirma que a proporção amostral não é apenas uma estatística intuitiva —
ela possui justificativa formal como estimador de máxima verossimilhança.
""")

#GRÁFICO: LOG-VEROSSIMILHANÇA 

st.markdown("---")
st.header("3. Gráfico da Log-verossimilhança")
st.markdown("""
A curva abaixo mostra o valor de $\\ell(\\theta)$ para cada valor de $\\theta \\in (0,1)$.
A linha vermelha indica o ponto de máximo, que é justamente o EMV $\\hat{\\theta} = k/N$.
""")

def loglik_binom(theta, k, n):
    if theta <= 0 or theta >= 1:
        return -np.inf
    return k * np.log(theta) + (n - k) * np.log(1 - theta)

theta_grid = np.linspace(0.001, 0.999, 1000)
ll_full = np.array([loglik_binom(t, sucessos, N) for t in theta_grid])
theta_hat = sucessos / N

fig_ll = go.Figure()

fig_ll.add_trace(go.Scatter(
    x=theta_grid,
    y=ll_full,
    mode='lines',
    name='Log-verossimilhança',
    line=dict(color='black', width=2),
    hovertemplate='θ = %{x:.4f}<br>ℓ(θ) = %{y:.2f}<extra></extra>'
))

fig_ll.add_vline(
    x=theta_hat,
    line=dict(color='red', width=2, dash='dash'),
    annotation_text=f'EMV = {theta_hat:.4f}',
    annotation_position='top right',
    annotation_font=dict(color='red', size=13)
)

fig_ll.update_layout(
    title='Log-verossimilhança Binomial — Titanic (N = 2201)',
    xaxis_title='θ (probabilidade de sobrevivência)',
    yaxis_title='ℓ(θ)',
    hovermode='x unified',
    height=450,
    legend=dict(yanchor="bottom", y=0.05, xanchor="left", x=0.05)
)

st.plotly_chart(fig_ll, use_container_width=True)

#COMPARAÇÃO: COMPLETO vs 1ª CLASSE

st.markdown("---")
st.header("4. Comparação: Amostra Completa vs 1ª Classe")
st.markdown("""
Aqui comparamos a curvatura da log-verossimilhança usando:
- **(i)** o conjunto completo (N = 2.201)
- **(ii)** apenas passageiros da 1ª classe

O gráfico da direita está **normalizado** (máximo deslocado para 0) para facilitar
a comparação visual da curvatura, independente da escala.
""")

tab_1st = tab[tab['Class'] == '1st']
N_1st   = tab_1st['Freq'].sum()
k_1st   = tab_1st.loc[tab_1st['Survived'] == 'Yes', 'Freq'].sum()
theta_hat_1st = k_1st / N_1st

ll_1st = np.array([loglik_binom(t, k_1st, N_1st) for t in theta_grid])

def normaliza(arr):
    return arr - arr.max()

fig2, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(theta_grid, ll_full, 'navy', lw=2, label=f'Completo (N={N})')
axes[0].plot(theta_grid, ll_1st, 'darkorange', lw=2, label=f'1ª Classe (N={N_1st})')
axes[0].axvline(theta_hat,     color='navy',       lw=1.5, linestyle='--')
axes[0].axvline(theta_hat_1st, color='darkorange', lw=1.5, linestyle='--')
axes[0].set_xlabel('θ', fontsize=12)
axes[0].set_ylabel('ℓ(θ)', fontsize=12)
axes[0].set_title('Escala original', fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(alpha=0.3)

axes[1].plot(theta_grid, normaliza(ll_full), 'navy', lw=2, label=f'Completo (N={N})')
axes[1].plot(theta_grid, normaliza(ll_1st), 'darkorange', lw=2, label=f'1ª Classe (N={N_1st})')
axes[1].axvline(theta_hat,     color='navy',       lw=1.5, linestyle='--',
                label=f'θ̂ completo = {theta_hat:.3f}')
axes[1].axvline(theta_hat_1st, color='darkorange', lw=1.5, linestyle='--',
                label=f'θ̂ 1ª classe = {theta_hat_1st:.3f}')
axes[1].set_ylim(-30, 1)
axes[1].set_xlabel('θ', fontsize=12)
axes[1].set_ylabel('ℓ(θ) − ℓ(θ̂)', fontsize=12)
axes[1].set_title('Curvatura comparada (normalizado)', fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(alpha=0.3)

plt.tight_layout()
st.pyplot(fig2)

#RESUMO E INTERPRETAÇÃO

# ============================================================
# SEÇÃO 5 — RESUMO E INTERPRETAÇÃO
# ============================================================
st.markdown("---")
st.header("5. Resumo e Interpretação")

I_full = N     / (theta_hat     * (1 - theta_hat))
I_1st  = N_1st / (theta_hat_1st * (1 - theta_hat_1st))

resumo = pd.DataFrame({
    'Métrica': ['N (tamanho amostral)', 'Sobreviventes (k)', 'EMV θ̂',
                'Informação de Fisher I(θ̂)', 'Erro-padrão EP(θ̂)'],
    'Completo': [N, sucessos, f"{theta_hat:.4f}",
                 f"{I_full:.2f}", f"{1/np.sqrt(I_full):.5f}"],
    '1ª Classe': [N_1st, k_1st, f"{theta_hat_1st:.4f}",
                  f"{I_1st:.2f}", f"{1/np.sqrt(I_1st):.5f}"]
})
st.dataframe(resumo, use_container_width=True, hide_index=True)

st.markdown("#### Onde a verossimilhança se concentra?")
st.markdown(r"""
A verossimilhança se concentra em torno do EMV $\hat{\theta} = k/N$.
No caso da amostra completa, a curva tem seu pico em $\hat{\theta} \approx 0{,}3230$ —
isso significa que, dado o que foi observado no Titanic, valores de $\theta$ próximos
de 0,32 são os mais compatíveis com os dados. Valores muito distantes desse ponto
(como 0,10 ou 0,90) têm verossimilhança quase zero.
""")

st.markdown("#### O que acontece quando reduzimos o tamanho da amostra?")
st.markdown(r"""
Quando filtramos apenas os passageiros da **1ª classe**, estamos estimando um modelo
**separado** só para esse grupo:

- $N = 325$ → total de passageiros da 1ª classe
- $k = 203$ → sobreviventes da 1ª classe
- $\hat{\theta} = 203/325 \approx 0{,}6246$

Ou seja, passageiros da 1ª classe tinham **62% de chance de sobreviver**,
bem diferente dos 32% da amostra completa. O objetivo da comparação é analisar
o efeito do tamanho amostral na **curvatura** da log-verossimilhança.
""")

st.markdown("#### Cálculo do erro-padrão")
st.markdown(r"""
Para a distribuição Binomial, a **Informação de Fisher** mede a curvatura da log-verossimilhança:

$$I(\theta) = \frac{N}{\theta(1-\theta)}$$

E o erro-padrão do EMV é:

$$EP(\hat{\theta}) = \frac{1}{\sqrt{I(\hat{\theta})}}$$

Para a **amostra completa**:

$$EP = \frac{1}{\sqrt{\dfrac{2201}{0{,}323 \times 0{,}677}}} \approx 0{,}010$$

Para a **1ª classe**:

$$EP = \frac{1}{\sqrt{\dfrac{325}{0{,}625 \times 0{,}375}}} \approx 0{,}027$$

Quanto maior a Informação de Fisher, mais acentuada é a curva e menor é o erro-padrão —
ou seja, mais precisa é a estimativa.
""")

st.markdown("#### Conclusão")
st.markdown(r"""
- **N grande (2201)** → curva estreita e acentuada → muita certeza sobre $\theta$ → $EP \approx 0{,}010$
- **N pequeno (325)** → curva larga e achatada → pouca certeza sobre $\theta$ → $EP \approx 0{,}027$

Com poucos dados, tem **menos informação** para determinar o valor real de $\theta$,
então muitos valores parecem igualmente plausíveis. Com muitos dados a evidência se acumula
e a curva "aperta" em torno do valor verdadeiro.

**Resumindo:** mais dados $\Rightarrow$ maior Informação de Fisher $\Rightarrow$ curva mais concentrada
$\Rightarrow$ estimativa mais precisa. Essa é a essência da propriedade de **consistência do EMV**.
""")