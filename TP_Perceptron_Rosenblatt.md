# TP/TD 1 : Le Perceptron de Frank Rosenblatt (1958)

## Objectifs :

- Comprendre et implémenter le modèle du **Perceptron de Frank Rosenblatt** pour la classification binaire.
- Passer d'une implémentation par boucles à une implémentation **vectorisée** avec NumPy.
- Étudier la règle d'apprentissage de Rosenblatt, la convergence (théorème de Novikoff), l'impact du taux d'apprentissage et de la normalisation des données (*Feature Scaling*).
- Identifier les limites du perceptron monocouche (problème **XOR**) et les dépasser par *Feature Engineering* ou par un réseau multicouche.

**Remarque :** Pour réaliser ce TP, il est nécessaire de maîtriser la vectorisation et le calcul matriciel avec NumPy.


```python
import copy
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=2)  # précision d'affichage réduite sur les tableaux NumPy
```

### Exercice 1 : Représentation du modèle du Perceptron

Dans cet exercice, nous reprenons le jeu de données d'entraînement du TD1 composé de $m = 4$ exemples ($i = 1, \dots, m$) et $n = 3$ caractéristiques $(x_1, x_2, x_3)$, associés à une étiquette binaire $y^{(i)} \in \{-1, +1\}$ :

| Exemple $i$ | $x_1$ | $x_2$ | $x_3$ | Étiquette $y$ |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 1 | 0 | 4 | $+1$ |
| 2 | 2 | 0 | 4 | $+1$ |
| 3 | 1 | 0 | 2 | $-1$ |
| 4 | 4 | 0 | 1 | $-1$ |

Créez deux tableaux NumPy `X_train` (matrice de forme `(4, 3)`) et `y_train` (vecteur de forme `(4,)`) afin de représenter ces données.


```python
X_train =np.array([[1,0,4],[2,0,4],[1,0,2],[4,0,1]])
y_train =np.array([1,1,-1,-1])
```


```python
print("X_train =", X_train, "| forme :", X_train.shape)   # attendu (4, 3)
print("y_train =", y_train, "| forme :", y_train.shape)   # attendu (4,)
```

    X_train = [[1 0 4]
     [2 0 4]
     [1 0 2]
     [4 0 1]] | forme : (4, 3)
    y_train = [ 1  1 -1 -1] | forme : (4,)
    

Les $m$ exemples sont stockés dans la matrice NumPy `X_train`. Chaque ligne $i \in \{1, \dots, m\}$ représente un exemple décrit par $n$ caractéristiques $x_1, \dots, x_n$ :

$$\mathbf{X} = 
\begin{pmatrix}
 x^{(1)}_1 & x^{(1)}_2 & \cdots & x^{(1)}_{n} \\
 x^{(2)}_1 & x^{(2)}_2 & \cdots & x^{(2)}_{n} \\
 \vdots & \vdots & \ddots & \vdots \\
 x^{(m)}_1 & x^{(m)}_2 & \cdots & x^{(m)}_{n}
\end{pmatrix}
$$

#### Intégration du biais : convention $w_0 x_0 = b$

Pour unifier le calcul vectoriel, on ajoute une entrée fictive constante $x_0 = 1$ associée au poids $w_0 = b$, de sorte que :
$$w_0 x_0 = b \quad (\text{avec } x_0 = 1)$$

**Notation augmentée :**
- $\mathbf{x}^{(i)} = (x^{(i)}_0, x^{(i)}_1, x^{(i)}_2, \dots, x^{(i)}_{n})$ avec $x^{(i)}_0 = 1$ pour tout $i \in \{1, \dots, m\}$.
- $\mathbf{w} = (w_0, w_1, w_2, \dots, w_{n})^T$ est le vecteur de poids de taille $n + 1$, où $w_0 = b$ représente le biais et $w_1, \dots, w_n$ les poids synaptiques associés à $x_1, \dots, x_n$.
- **Avantage en Python :** l'indice `0` correspond exactement au biais ($x_0, w_0$), et les indices `1` à `n` correspondent exactement à $x_1, \dots, x_n$ et $w_1, \dots, w_n$ !

Complétez la fonction `add_bias(X)` qui ajoute la colonne $x_0 = 1$ en première position de la matrice `X`, puis affichez `X_train_b` et `y_train` :


```python
def add_bias(X):
    """
    Ajoute une colonne de 1 (x_0 = 1) en première position de la matrice X.
    Transforme (m, n) en (m, n + 1).
    """
    # Votre code ici (indice : np.ones et np.hstack ou np.c_)
    # Nombres de lignes=Nombres d'exemples
    m=X.shape[0]
    # Colonne de 1
    ones=np.ones((m,1))
    # on colle la colonne de 1 à gauche de X
    return np.hstack((ones,X))

X_train_b = add_bias(X_train)
print(f"Taille de X_train_b : {X_train_b.shape}, Type : {type(X_train_b)}")
print(X_train_b)
print(f"Taille de y_train : {y_train.shape}, Type : {type(y_train)}")
print(y_train)
```

    Taille de X_train_b : (4, 4), Type : <class 'numpy.ndarray'>
    [[1. 1. 0. 4.]
     [1. 2. 0. 4.]
     [1. 1. 0. 2.]
     [1. 4. 0. 1.]]
    Taille de y_train : (4,), Type : <class 'numpy.ndarray'>
    [ 1  1 -1 -1]
    

#### Modèle mathématique du Perceptron

Un perceptron calcule d'abord le **potentiel d'activation** (somme pondérée incluant le biais $w_0 x_0 = b$) :
$$z = w_0 x_0 + w_1 x_1 + \cdots + w_{n} x_{n} = \sum_{j=0}^{n} w_j x_j = \mathbf{w} \cdot \mathbf{x} \tag{1}$$
puis applique la **fonction d'activation signe** (échelon bipolaire) :
$$\hat{y} = \operatorname{signe}(z) = 
\begin{cases}
 +1 & \text{si } z \ge 0, \\
 -1 & \text{si } z < 0.
\end{cases} \tag{2}$$

Pour tester votre implémentation, nous initialisons $\mathbf{w} = (w_0, w_1, w_2, w_3)$ avec les poids optimaux trouvés manuellement dans le TD1 ($w_0 = b = -2{,}4$, $w_1 = -1{,}2$, $w_2 = 0$, $w_3 = 1{,}6$) :


```python
w_init = np.array([-2.4, -1.2, 0.0, 1.6])  # [w_0, w_1, w_2, w_3]
```

Complétez la fonction d'activation `activation_signe(z)` (elle doit fonctionner aussi bien pour un scalaire que pour un tableau NumPy, en utilisant par exemple `np.where`) :


```python
def activation_signe(z):
    """
    Fonction d'activation signe (bipolaire).
    Retourne +1 si z >= 0, sinon -1.
    """
    # code  de la fonction d'activation
    return np.where(z >= 0 ,1 ,-1)
```

Complétez la fonction `predict_one_example_loop(x, w)` qui calcule la prédiction pour **un seul exemple** $\mathbf{x} = (x_0, x_1, \dots, x_n)$ à l'aide d'une boucle `for` sur $j = 0, \dots, n$ :


```python
def predict_one_example_loop(X, w):
    """
    Prédiction d'un seul exemple avec le perceptron (version boucle).

    Args:
      x (ndarray): Exemple augmenté (x_0=1, x_1, ..., x_n) de forme (n+1,)
      w (ndarray): Vecteur de poids (w_0, w_1, ..., w_n) de forme (n+1,)

    Returns:
      y_hat (float): Classe prédite (+1 ou -1)
    """
    z = 0.0
    # Code predict_one_example_loop(X, w)
    for j in range(len(X)):
        z+=X[j]*w[j]    
    # ------------------------------
    return activation_signe(z)
```

Testez votre fonction sur le premier exemple ($i = 1$) de `X_train_b` :


```python
# Obtenir le premier exemple (indice 0 en Python)
exemple_1 = X_train_b[0]                            # indice 0 en Python = exemple 1
print(f"Données (x0=1, x1, x2, x3) : {exemple_1}, Étiquette réelle : {y_train[0]}")
 
y_hat = predict_one_example_loop(exemple_1, w_init)
print(f"Classe prédite : {y_hat}")
```

    Données (x0=1, x1, x2, x3) : [1. 1. 0. 4.], Étiquette réelle : 1
    Classe prédite : 1
    

Implémentez maintenant la version **vectorisée** `predict(X_b, w)` en utilisant le produit scalaire (`np.dot`) afin de pouvoir prédire aussi bien un exemple unique qu'une matrice entière $\mathbf{X}_b$ :
$$\hat{\mathbf{y}} = \operatorname{signe}(\mathbf{X}_b\mathbf{w}) \tag{3}$$


```python
def predict(X_b, w):
    return activation_signe(np.dot(X_b, w))
    """
    Prédiction vectorisée avec le perceptron.
    Args:
      X_b (ndarray): Un exemple (n+1,) ou une matrice de m exemples (m, n+1)
      w   (ndarray): Vecteur de poids (w_0, w_1, ..., w_n) de forme (n+1,)
    Returns:
      y_hat (float ou ndarray): Classe(s) prédite(s) (+1 ou -1)
    """
```

Testez `predict` sur le premier exemple, puis sur l'ensemble des exemples `X_train_b` :


```python
# Prédiction pour un seul exemple
print("Prédiction exemple 1 :", predict(X_train_b[0], w_init))
# Prédiction pour tous les exemples
y_pred_all = predict(X_train_b, w_init)
print(f"Prédictions : {y_pred_all} | Étiquettes réelles : {y_train}")
```

    Prédiction exemple 1 : 1
    Prédictions : [ 1  1 -1 -1] | Étiquettes réelles : [ 1  1 -1 -1]
    

Qu'est-ce que vous remarquez ? Peut-on utiliser la fonction `predict_one_example_loop` directement sur toute la matrice `X_train_b` ?

**Réponse :** Les prédictions sont identiques aux étiquettes réelles : les poids du TD1 séparent parfaitement les 4 exemples. `predict` accepte indifféremment un vecteur `(n+1,)` ou une matrice `(m, n+1)`, car `np.dot` et `np.where` gèrent les deux cas.
En revanche, on ne peut pas utiliser `predict_one_example_loop` directement sur toute la matrice : elle est écrite pour un seul exemple (`x[j]` serait alors une ligne entière et non un scalaire, `z` deviendrait un tableau, et le résultat n'aurait plus de sens par rapport à la boucle sur les poids). Il faudrait ajouter une boucle externe sur les exemples, beaucoup plus lente que la version vectorisée.

### Exercice 2 : Mesure de l'erreur et taux d'exactitude

Contrairement à la régression linéaire (qui utilise l'erreur quadratique moyenne), le perceptron est un classifieur binaire. On évalue ses performances sur les $m$ exemples ($i = 1, \dots, m$) à l'aide :
1. Du **nombre d'erreurs de classification** :
$$E(\mathbf{w}) = \sum_{i=1}^{m} \mathbb{I}\bigl(\hat{y}^{(i)} \neq y^{(i)}\bigr) \tag{4}$$
2. Du **taux d'exactitude (*accuracy*)** :
$$\text{Accuracy}(\mathbf{w}) = \frac{1}{m}\sum_{i=1}^{m} \mathbb{I}\bigl(\hat{y}^{(i)} = y^{(i)}\bigr) = 1 - \frac{E(\mathbf{w})}{m} \tag{5}$$
3. De la **fonction de coût du perceptron (critère de Rosenblatt)**, qui pénalise les exemples mal classés proportionnellement à leur distance algébrique à l'hyperplan :
$$J(\mathbf{w}) = \sum_{i=1}^{m} \max\Bigl(0,\; -y^{(i)}(\mathbf{w} \cdot \mathbf{x}^{(i)})\Bigr) \tag{6}$$

Complétez d'abord la fonction `compute_errors_loop` utilisant une boucle, puis la version vectorisée `compute_metrics` :


```python
def compute_errors_loop(X_b, y, w):
    """
    Calcule le nombre d'erreurs de classification avec une boucle.
    """
    m = X_b.shape[0]
    errors = 0
    for i in range(m):
        if predict_one_example_loop(X_b[i], w) != y[i]:
           errors += 1
    return errors

def compute_metrics(X_b, y, w):
    """
    Calcule de façon vectorisée :
      - errors   : nombre d'exemples mal classés
      - accuracy : taux de bonne classification (entre 0 et 1)
      - cost     : critère de Rosenblatt J(w)
    """
    m = X_b.shape[0]
    y_hat = predict(X_b, w)
    errors = int(np.sum(y_hat != y))
    accuracy = 1 - errors / m
    cost = float(np.sum(np.maximum(0, -y * (X_b @ w))))   # critère de Rosenblatt
    return errors, accuracy, cost
```

Testez vos fonctions avec `w_init`, puis avec un vecteur de poids nul (`np.zeros(4)`).

**Résultat attendu :**
- Avec `w_init` : `0` erreur, `accuracy = 1.0`, `cost = 0.0`.
- Avec des poids nuls : `2` erreurs, `accuracy = 0.5`, `cost = 0.0`.


```python
print("Avec w_init     :", compute_metrics(X_train_b, y_train, w_init))
print("Avec poids nuls :", compute_metrics(X_train_b, y_train, np.zeros(4)))
```

    Avec w_init     : (0, 1.0, 0.0)
    Avec poids nuls : (2, 0.5, 0.0)
    

### Exercice 3 : Algorithme d'apprentissage du Perceptron de Rosenblatt

L'algorithme d'apprentissage de **Frank Rosenblatt** met à jour le vecteur de poids $\mathbf{w} = (w_0, w_1, \dots, w_n)^T$ **en ligne** (exemple par exemple) à chaque erreur de prédiction :

Pour chaque époque $t = 1, \dots, T$ :
- Pour chaque exemple $(\mathbf{x}^{(i)}, y^{(i)})$ ($i = 1, \dots, m$) :
  1. Calculer $\hat{y}^{(i)} = \operatorname{signe}(\mathbf{w} \cdot \mathbf{x}^{(i)})$
  2. Mettre à jour tous les poids (y compris le biais $w_0$ puisque $x^{(i)}_0 = 1$) :
  $$w_j \leftarrow w_j + \eta \bigl(y^{(i)} - \hat{y}^{(i)}\bigr) x^{(i)}_j \qquad \text{pour } j = 0, 1, \dots, n \tag{7}$$
  ou sous forme vectorielle :
  $$\mathbf{w} \leftarrow \mathbf{w} + \eta \bigl(y^{(i)} - \hat{y}^{(i)}\bigr) \mathbf{x}^{(i)} \tag{8}$$
- Si aucune erreur n'a été commise durant toute l'époque, l'algorithme a **convergé** et on peut s'arrêter.

*(Remarque : lorsque $\hat{y}^{(i)} = y^{(i)}$, le terme $y^{(i)} - \hat{y}^{(i)}$ est nul et aucune mise à jour n'a lieu.)*

Complétez la fonction `train_perceptron` ci-dessous :


```python
def train_perceptron(X_b, y, w_in, eta=0.2, max_epochs=100, verbose=True):
    """
    Entraîne un perceptron de Rosenblatt.

    Args:
      X_b (ndarray (m, n+1)) : Données augmentées (colonne 0 = x_0 = 1)
      y (ndarray (m,))       : Étiquettes (+1 ou -1)
      w_in (ndarray (n+1,))  : Poids initiaux [w_0, w_1, ..., w_n]
      eta (float)            : Taux d'apprentissage (pas)
      max_epochs (int)       : Nombre maximal d'époques
      verbose (bool)         : Afficher la progression

    Returns:
      w (ndarray (n+1,))     : Poids finaux [w_0, w_1, ..., w_n]
      history (dict)         : Historique ('errors', 'params', 'epochs')
    """
    m = X_b.shape[0]
    w = copy.deepcopy(w_in).astype(float)
    history = {"errors": [], "params": [], "epochs": []}
    
    for epoch in range(1, max_epochs + 1):
        errors = 0
        for i in range(m):
            # Prédiction
            y_hat = activation_signe(np.dot(w, X_b[i]))
            # Mise à jour en cas d'erreur
            if y_hat != y[i]:
                w = w + eta * (y[i] - y_hat) * X_b[i]
                errors += 1
        history["errors"].append(errors)
        history["params"].append(w.copy())
        history["epochs"].append(epoch)

        if verbose:
            print(f"Époque {epoch:3d} | Erreurs : {errors:2d} | w = {w}")

        # Critère d'arrêt : 0 erreur sur l'époque
        if errors == 0:
            if verbose:
                print(f"--> Convergence atteinte à l'époque {epoch} !")
            break

    return w, history
```

#### Entraînement sur les données du TD1

Initialisez $\mathbf{w} = (w_0, w_1, w_2, w_3) = (0, 0, 0, 0)$ et $\eta = 0{,}2$, puis lancez l'entraînement.

**Résultat attendu (identique au calcul manuel du TD1) :**
- Convergence à l'époque **15**
- Poids finaux : `w = [-2.4, -1.2, 0.0, 1.6]` (soit $w_0 = b = -2{,}4$, $w_1 = -1{,}2$, $w_2 = 0$, $w_3 = 1{,}6$)


```python
initial_w = np.zeros(X_train_b.shape[1])
eta = 0.2

w_final, hist = train_perceptron(X_train_b, y_train, initial_w, eta=eta, max_epochs=100)

print(f"\nParamètres finaux [w0, w1, w2, w3] : {w_final}")
print(f"Prédictions : {predict(X_train_b, w_final)} | Cibles : {y_train}")
```

    Époque   1 | Erreurs :  1 | w = [-0.4 -0.4  0.  -0.8]
    Époque   2 | Erreurs :  2 | w = [-0.4 -0.4  0.   0. ]
    Époque   3 | Erreurs :  2 | w = [-0.4 -0.4  0.   0.8]
    Époque   4 | Erreurs :  1 | w = [-0.8 -0.8  0.   0. ]
    Époque   5 | Erreurs :  2 | w = [-0.8 -0.8  0.   0.8]
    Époque   6 | Erreurs :  1 | w = [-1.2 -1.2  0.   0. ]
    Époque   7 | Erreurs :  2 | w = [-1.2 -1.2  0.   0.8]
    Époque   8 | Erreurs :  2 | w = [-1.2 -0.8  0.   1.6]
    Époque   9 | Erreurs :  1 | w = [-1.6 -1.2  0.   0.8]
    Époque  10 | Erreurs :  2 | w = [-1.6 -0.8  0.   1.6]
    Époque  11 | Erreurs :  1 | w = [-2.  -1.2  0.   0.8]
    Époque  12 | Erreurs :  2 | w = [-2.  -0.8  0.   1.6]
    Époque  13 | Erreurs :  1 | w = [-2.4 -1.2  0.   0.8]
    Époque  14 | Erreurs :  2 | w = [-2.4 -1.2  0.   1.6]
    Époque  15 | Erreurs :  0 | w = [-2.4 -1.2  0.   1.6]
    --> Convergence atteinte à l'époque 15 !
    
    Paramètres finaux [w0, w1, w2, w3] : [-2.4 -1.2  0.   1.6]
    Prédictions : [ 1  1 -1 -1] | Cibles : [ 1  1 -1 -1]
    

Tracez côte à côte :
1. L'évolution du **nombre d'erreurs par époque**.
2. Les 4 points d'entraînement dans le plan $(x_1, x_3)$ ainsi que la **droite séparatrice** $w_0 + w_1 x_1 + w_3 x_3 = 0$.


```python
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

# 1. Courbe d'erreurs par époque
ax[0].plot(hist["epochs"], hist["errors"], 'o-')
ax[0].set_xlabel("Époque")
ax[0].set_ylabel("Nombre d'erreurs")
ax[0].set_title("Erreurs par époque")
ax[0].grid(True, alpha=0.3)

# 2. Plan (x1, x3) et droite séparatrice  w0 + w1*x1 + w3*x3 = 0
x1, x3 = X_train[:, 0], X_train[:, 2]
ax[1].scatter(x1[y_train == 1],  x3[y_train == 1],  c='tab:blue', label='Classe +1')
ax[1].scatter(x1[y_train == -1], x3[y_train == -1], c='tab:red', marker='x', label='Classe -1')

w0, w1, w2, w3 = w_final
x1_line = np.linspace(0, 5, 100)
x3_line = -(w0 + w1 * x1_line) / w3       # valable car w3 != 0
ax[1].plot(x1_line, x3_line, 'k--', label='Droite séparatrice')
ax[1].set_xlim(0, 5); ax[1].set_ylim(0, 5)
ax[1].set_xlabel('$x_1$'); ax[1].set_ylabel('$x_3$')
ax[1].legend(); ax[1].grid(True, alpha=0.3)
ax[1].set_title("Frontière de décision")

plt.tight_layout()
plt.show()
```


    
![png](output_34_0.png)
    


### Exercice 4 : Taux d'apprentissage $\eta$ et initialisation

Générons maintenant un jeu de données synthétique 2D linéairement séparable ($m = 60$ exemples, $n = 2$ caractéristiques $x_1, x_2$) pour étudier l'influence du taux d'apprentissage $\eta$ et de l'initialisation.


```python
rng = np.random.default_rng(7)
X_pos = rng.normal(loc=[3.0, 3.0], scale=0.8, size=(30, 2))
X_neg = rng.normal(loc=[-1.0, -1.0], scale=0.8, size=(30, 2))
X_2d = np.vstack([X_pos, X_neg])
y_2d = np.array([1]*30 + [-1]*30, dtype=float)

# Mélanger les données
perm = rng.permutation(len(y_2d))
X_2d, y_2d = X_2d[perm], y_2d[perm]
X_2d_b = add_bias(X_2d)

plt.figure(figsize=(5, 4))
plt.scatter(X_2d[y_2d == 1, 0], X_2d[y_2d == 1, 1], c='tab:blue', label='Classe +1')
plt.scatter(X_2d[y_2d == -1, 0], X_2d[y_2d == -1, 1], c='tab:red', marker='x', label='Classe -1')
plt.xlabel('$x_1$'); plt.ylabel('$x_2$'); plt.legend(); plt.grid(True, alpha=0.3)
plt.title('Jeu de données 2D linéairement séparable')
plt.show()
```


    
![png](output_37_0.png)
    


Entraînez le perceptron sur `(X_2d_b, y_2d)` pour trois valeurs du taux d'apprentissage : $\eta \in \{1.0,\; 0.1,\; 0.001\}$ :
- **Expérience A :** avec une initialisation **nulle** (`w_in = [0, 0, 0]`).
- **Expérience B :** avec une initialisation **non nulle** (`w_in = [3.0, -5.0, 5.0]`, soit $w_0 = 3$, $w_1 = -5$, $w_2 = 5$).

Comparez le nombre d'époques nécessaires à la convergence dans chaque cas.


```python
etas = [1.0, 0.1, 0.001]
print("=== Expérience A : Initialisation nulle ===")
for eta in etas:
    w, h = train_perceptron(X_2d_b, y_2d, np.zeros(3), eta=eta, max_epochs=10000, verbose=False)
    print(f"eta = {eta:<6} | époques : {len(h['epochs']):5d} | erreurs finales : {h['errors'][-1]} | w = {w}")

print("\n=== Expérience B : Initialisation non nulle ===")
for eta in etas:
    w, h = train_perceptron(X_2d_b, y_2d, np.array([3.0, -5.0, 5.0]), eta=eta, max_epochs=10000, verbose=False)
    print(f"eta = {eta:<6} | époques : {len(h['epochs']):5d} | erreurs finales : {h['errors'][-1]} | w = {w}")

```

    === Expérience A : Initialisation nulle ===
    eta = 1.0    | époques :     2 | erreurs finales : 0 | w = [-2.    3.65  2.13]
    eta = 0.1    | époques :     2 | erreurs finales : 0 | w = [-0.2   0.37  0.21]
    eta = 0.001  | époques :     2 | erreurs finales : 0 | w = [-0.  0.  0.]
    
    === Expérience B : Initialisation non nulle ===
    eta = 1.0    | époques :     3 | erreurs finales : 0 | w = [-3.    7.35  6.46]
    eta = 0.1    | époques :    13 | erreurs finales : 0 | w = [-2.4   1.55  4.44]
    eta = 0.001  | époques :  1166 | erreurs finales : 0 | w = [-2.41  1.31  4.46]
    

Qu'est-ce que vous remarquez entre l'expérience A et l'expérience B ? Pourquoi $\eta$ n'influence-t-il pas le nombre d'époques lorsque $\mathbf{w}^{(0)} = \mathbf{0}$ ?

**Réponse :**
- Expérience A ( Initialisation nulle) : le nombre d'époques est le même (2) quel que soit $\eta$.
- Expérience B (Initialisation non nulle) : le nombre d'époques dépend fortement de $\eta$ : plus $\eta$ est petit, plus la convergence est lente (1166 époques pour $\eta = 0{,}001$), car les corrections sont minuscules face à une initialisation $|\mathbf{w}^{(0)}|$ « grande » qui est loin de la solution.
Explication : la règle de mise à jour est $\mathbf{w} \leftarrow \mathbf{w} + \eta,(y - \hat y),\mathbf{x}$. Si $\mathbf{w}^{(0)} = \mathbf{0}$, alors par récurrence $\mathbf{w}^{(t)} = \eta,\mathbf{v}^{(t)}$ où $\mathbf{v}^{(t)}$ ne dépend pas de $\eta$ (il est construit avec $\eta = 1$). Or la fonction signe est invariante par multiplication par un scalaire positif : $\operatorname{signe}(\eta,\mathbf{v}\cdot\mathbf{x}) = \operatorname{signe}(\mathbf{v}\cdot\mathbf{x})$ (avec la convention $\operatorname{signe}(0) = +1$ aussi). Les prédictions, donc les erreurs et les époques, sont les mêmes pour tout $\eta > 0$ : $\eta$ ne change que l'échelle des poids. Avec une initialisation non nulle, ce n'est plus vrai : $\mathbf{w}^{(0)}$ fixe une échelle absolue, et $\eta$ détermine combien de corrections sont nécessaires pour la « rattraper ».


### Exercice 5 : Normalisation des caractéristiques (*Feature Scaling*)

Considérons un problème de classification immobilière à deux caractéristiques d'échelles très différentes :
- $x_1$ : **Surface** (entre $500$ et $2500\text{ m}^2$)
- $x_2$ : **Nombre de chambres** (entre $1$ et $6$)
- $y \in \{-1, +1\}$ : Logement abordable ($-1$) vs Logement haut de gamme ($+1$).


```python
rng = np.random.default_rng(42)
n_samples = 60
surface = rng.uniform(500, 2500, n_samples)
chambres = rng.uniform(1, 6, n_samples)
X_houses = np.column_stack([surface, chambres])
y_houses = np.where(0.002 * surface + 0.8 * chambres - 5.5 >= 0, 1.0, -1.0)

print("Plage Surface  (x1) :", X_houses[:, 0].min().round(1), "à", X_houses[:, 0].max().round(1))
print("Plage Chambres (x2) :", X_houses[:, 1].min().round(1), "à", X_houses[:, 1].max().round(1))
```

    Plage Surface  (x1) : 514.7 à 2451.2
    Plage Chambres (x2) : 1.1 à 5.8
    

Rappel sur la **normalisation par le score Z (standardisation)** pour chaque caractéristique $j \in \{1, \dots, n\}$ :
$$x^{(i)}_j \leftarrow \frac{x^{(i)}_j - \mu_j}{\sigma_j} \qquad (i = 1, \dots, m) \tag{9}$$
où $\mu_j = \frac{1}{m}\sum_{i=1}^{m} x^{(i)}_j$ est la moyenne de la caractéristique $j$ et $\sigma_j$ son écart type.

**Attention :** on normalise uniquement les caractéristiques $(x_1, \dots, x_n)$ **avant** d'ajouter la colonne de biais $x_0 = 1$ (l'écart type de $x_0$ étant nul).

Complétez la fonction `zscore_normalize_features(X)` :


```python
def zscore_normalize_features(X):
    """
    Normalisation Z-score par colonne (sur les caractéristiques x_1, ..., x_n).

    Args:
      X (ndarray (m, n)) : données brutes (sans la colonne x_0 = 1)

    Returns:
      X_norm (ndarray (m, n)) : données centrées et réduites
      mu (ndarray (n,))       : moyenne par caractéristique
      sigma (ndarray (n,))    : écart type par caractéristique
    """
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    X_norm = (X - mu) / sigma
    return X_norm, mu, sigma
```

Comparez la convergence du perceptron (`eta = 0.1`, `max_epochs = 5000`, initialisation nulle) sur `add_bias(X_houses)` (données brutes) puis sur `add_bias(X_houses_norm)` (données normalisées) :


```python
# 1. Entraînement sur données brutes
X_houses_b = add_bias(X_houses)
w_raw, h_raw = train_perceptron(X_houses_b, y_houses, np.zeros(3), eta=0.1, max_epochs=5000, verbose=False)
print(f"Brut      : {len(h_raw['epochs'])} époques, erreurs finales = {h_raw['errors'][-1]}, w = {w_raw}")
# 2. Normalisation puis ajout du biais et entraînement
X_houses_norm, mu, sigma = zscore_normalize_features(X_houses)
X_houses_norm_b = add_bias(X_houses_norm)
w_norm, h_norm = train_perceptron(X_houses_norm_b, y_houses, np.zeros(3), eta=0.1, max_epochs=5000, verbose=False)
print(f"Normalisé : {len(h_norm['epochs'])} époques, erreurs finales = {h_norm['errors'][-1]}, w = {w_norm}")

```

    Brut      : 5000 époques, erreurs finales = 28, w = [-5513.      99.53  1414.4 ]
    Normalisé : 4 époques, erreurs finales = 0, w = [0.2  0.79 0.68]
    

Qu'est-ce que vous observez ? Expliquez ce phénomène à l'aide du **théorème de convergence de Novikoff**, qui borne le nombre maximal de mises à jour par $(R / \gamma)^2$ (où $R = \max_{1 \le i \le m} \|\mathbf{x}^{(i)}\|$ est le rayon des données et $\gamma$ la marge géométrique).

**Réponse :**
Sur les données brutes, le perceptron ne converge pas en 5000 époques (il reste 28 erreurs), alors que les données sont linéairement séparables par construction. Sur les données normalisées, il converge en seulement 4 époques.
Explication par le théorème de Novikoff : si les données sont séparables avec une marge géométrique $\gamma$ et contenues dans une boule de rayon $R = \max_i |\mathbf{x}^{(i)}|$, le nombre de mises à jour est au plus $(R/\gamma)^2$.
- **Données brutes** : la surface (500 à 2500) domine la norme, donc $R \approx 2451$ (la colonne de biais et les chambres sont négligeables). La marge $\gamma$ (mesurée avec un vecteur $\mathbf{w}$ unitaire) est, elle, petite, car la frontière dépend surtout de la caractéristique « chambres » de petite échelle (coefficient $0{,}8$ contre $0{,}002$ pour la surface) : le rapport $R/\gamma$ est donc énorme, et la borne sur le nombre de mises à jour devient gigantesque (ce qui explique qu'on n'atteint pas la convergence en 5000 époques).
- **Données normalisées** : toutes les caractéristiques ont une moyenne nulle et un écart type 1, donc $R \approx 2{,}4$ (au lieu de 2451) et la marge relative est bien meilleure : $(R/\gamma)^2$ est faible, d'où une convergence en 4 époques.
La normalisation réduit donc $R$ et améliore le conditionnement du problème (échelles comparables), ce qui diminue fortement la borne et le temps de convergence.


### Exercice 6 : Limites du Perceptron (XOR), Feature Engineering et Réseau Multicouche

#### 6.1 Portes logiques ET, OU et XOR

Testez votre fonction `train_perceptron` sur les trois tables de vérité binaires ($y \in \{-1, +1\}$) : **ET**, **OU** et **XOR**.


```python
X_logic = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
X_logic_b = add_bias(X_logic)
y_and   = np.array([-1, -1, -1,  1], dtype=float)
y_or    = np.array([-1,  1,  1,  1], dtype=float)
y_xor   = np.array([-1,  1,  1, -1], dtype=float)

# Entraînez un perceptron sur ET, OU puis XOR (max_epochs=50, eta=0.2)
for nom, y in [("ET", y_and), ("OU", y_or), ("XOR", y_xor)]:
    w, h = train_perceptron(X_logic_b, y, np.zeros(3), eta=0.2, max_epochs=50, verbose=False)
    print(f"{nom:3s} | époques : {len(h['epochs']):2d} | erreurs finales : {h['errors'][-1]} "
          f"| w = {w} | prédictions = {predict(X_logic_b, w)}")
```

    ET  | époques :  4 | erreurs finales : 0 | w = [-0.8  0.8  0.4] | prédictions = [-1 -1 -1  1]
    OU  | époques :  4 | erreurs finales : 0 | w = [-0.4  0.4  0.4] | prédictions = [-1  1  1  1]
    XOR | époques : 50 | erreurs finales : 4 | w = [ 0.  -0.4  0. ] | prédictions = [ 1  1 -1 -1]
    

Que constatez-vous pour la porte **XOR** ? Pourquoi le perceptron de Rosenblatt ne converge-t-il pas ?

**Réponse :** 
ET et OU convergent en 4 époques, mais pour XOR l'algorithme tourne jusqu'à `max_epochs` sans jamais atteindre 0 erreur (les poids oscillent, le nombre d'erreurs par époque ne tombe pas à 0). La raison est que XOR n'est pas linéairement séparable : dans le plan $(x_1, x_2)$, les points $(0,1)$ et $(1,0)$ (classe $+1$) et $(0,0)$ et $(1,1)$ (classe $-1$) ne peuvent pas être séparés par une seule droite (les deux segments joignant les points de chaque classe se croisent). Un perceptron monocouche n'a qu'une frontière linéaire $\mathbf{w}\cdot\mathbf{x} = 0$, et le théorème de convergence de Novikoff exige la séparabilité linéaire ($\gamma > 0$), qui n'est pas satisfaite ici.

#### 6.2 Solution 1 : *Feature Engineering* (caractéristique polynomiale)

Tout comme pour la régression polynomiale, nous pouvons projeter les données dans un espace de dimension supérieure en ajoutant la caractéristique d'interaction $x_3 = x_1 \cdot x_2$ :
$$\Phi(x_1, x_2) = (x_0=1,\; x_1,\; x_2,\; x_1 x_2)$$
Construisez `X_xor_poly_b` de forme `(4, 4)` et entraînez le perceptron dessus. Vérifiez la convergence !


```python
X_xor_poly   = np.column_stack([X_logic, X_logic[:, 0] * X_logic[:, 1]])  # x1, x2, x1*x2
X_xor_poly_b = add_bias(X_xor_poly)
w_xor, hist_xor = train_perceptron(X_xor_poly_b, y_xor, np.zeros(4), eta=0.2, max_epochs=100, verbose=False)

print("Poids finaux [w0, w1, w2, w3] :", w_xor)
print("Prédictions XOR (avec x1*x2)  :", predict(X_xor_poly_b, w_xor))
```

    Poids finaux [w0, w1, w2, w3] : [-0.4  0.4  0.4 -1.2]
    Prédictions XOR (avec x1*x2)  : [-1  1  1 -1]
    

#### 6.3 Solution 2 : Réseau de neurones multicouche (Perceptron Multicouche / MLP)

En utilisant les poids trouvés à l'exercice 2.3 du TD1 (avec la décomposition $x_1 \oplus x_2 = (x_1 \lor x_2) \land \neg(x_1 \land x_2)$ et la convention $w_0 x_0 + w_1 x_1 + w_2 x_2 > 0$), implémentez la fonction `predict_xor_mlp(X)` combinant une couche cachée de deux perceptrons ($h_1$ pour OU, $h_2$ pour ET) et un neurone de sortie $y$.


```python
def heaviside(z):
    """Fonction d'activation échelon {0, 1} utilisée dans l'Exercice 2 du TD1."""
    return np.where(z > 0, 1, 0)

def predict_xor_mlp(X):
    """
    Calcule XOR via un réseau à 1 couche cachée (2 neurones cachés + 1 sortie).
    Utilise la convention w_0 x_0 + w_1 x_1 + w_2 x_2 > 0 (avec x_0 = 1).
    """
    X_b = add_bias(X)
    # Couche cachée : h1 (OU : w = [-0.5, 1, 1]) et h2 (ET : w = [-1.5, 1, 1])
    h1 = heaviside(X_b @ np.array([-0.5, 1, 1]))
    h2 = heaviside(X_b @ np.array([-1.5, 1, 1]))
    # Couche de sortie : y = h1 ET (NON h2) avec w = [-0.5, 1, -1]
    H_b = np.column_stack([np.ones(len(h1)), h1, h2])
    y = heaviside(H_b @ np.array([-0.5, 1, -1]))
    return y
print("Entrées (x1, x2) :\n", X_logic)
print("Sorties MLP XOR  :", predict_xor_mlp(X_logic))
```

    Entrées (x1, x2) :
     [[0. 0.]
     [0. 1.]
     [1. 0.]
     [1. 1.]]
    Sorties MLP XOR  : [0 1 1 0]
    

### Exercice 7 (Optionnel) : Utilisation de `scikit-learn`

Utilisez `StandardScaler` et `Perceptron` de la bibliothèque `scikit-learn` (`sklearn.preprocessing` et `sklearn.linear_model`) sur le jeu de données `X_houses, y_houses` de l'exercice 5. Comparez le score (*accuracy*), le biais `intercept_[0]` (correspondant à $w_0 = b$) et les poids `coef_[0]` (correspondant à $w_1, w_2$) avec votre propre implémentation.


```python
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_houses)

clf = Perceptron(max_iter=1000, tol=None, eta0=0.1, random_state=0)
clf.fit(X_scaled, y_houses)

print("Accuracy sklearn  :", clf.score(X_scaled, y_houses))
print("Biais w0 (sklearn):", clf.intercept_[0])
print("Poids w1, w2      :", clf.coef_[0])

print("\nMon implémentation :")
print("Accuracy :", compute_metrics(X_houses_norm_b, y_houses, w_norm)[1])
print("w0 =", w_norm[0], "| w1, w2 =", w_norm[1:])
```

    Accuracy sklearn  : 1.0
    Biais w0 (sklearn): 0.1
    Poids w1, w2      : [0.42 0.36]
    
    Mon implémentation :
    Accuracy : 1.0
    w0 = 0.2 | w1, w2 = [0.79 0.68]
    
