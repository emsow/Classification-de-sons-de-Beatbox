#!/usr/bin/env python
# coding: utf-8

# # Mini-Projet 2025 :  Détection de sons de Beatbox
# 
# ## Nom de l'étudiant : SOW Elhadj 
# 
# L'objectif de ce TP consiste à détecter et reconnaître les différents sons de 
# beatbox à partir de fichiers sonores au format *.wav* via l'analyse cepstrale.
# 
# 
# <img src="./Sons_Beatbox.png" width="800">
# 
# 
# 
# Vous disposez d'une base d'enregistrements de beatbox. Il faut reconnaître 
# les 12 sons beatbox suivants :
# 
#  'cymbale_expiree', 'cymbale_inspiree', 'hihat_humming', 'hihat_power ferme', 
# 'hihat_power ouvert', 'kick_humming',  'kick_power','rimshot_humming', 
# 'rimshot_power', 'snare_humming', 'snare_power', 'snare_power inverse'
# 
# 
# **Source :** Paroni, Annalisa, et al. *Vocal drum sounds in human beatboxing: An acoustic and articulatory exploration using electromagnetic articulography.* The Journal of the Acoustical Society of America 149.1 (2021): 191-206.
# 


import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
import math


# # Chargement des données 
# 
# 
# Le fichier source sur lequel vous travaillez est la conversion des 
# enregistrements audio en matrice de paramètres appélés 
# MFCC (Mel Frequency Cepstral Coefficient) en utilisant la librairie python *librosa*. 
# Ces paramètres permettent d'extraire au mieux le contenu vocal fréquenciel 
# du signal audio.
# 
# La matrice de données est composée d'autant de vecteurs lignes que de fichiers 
# audio. Le nombre de colonnes correspond à la dimension du vecteur moyen 
# représentatif des MFCC : ici 13.



# Chargement des données à partir d'un fichier matlab .mat
import scipy.io as sio
test = sio.loadmat('2016HBXX_effets_mfcc_nodeltas_XY_nozcaPerFile_zcaX.mat')


# data = matrice des données : nombre d'enregistrements x 13 coefficients
data=test['X']
data=np.array(data)
data=data.astype('float64')
print('Dimension de la matrice des MFCC :',data.shape)

# label = Numéro correspondant à un son de beatbox associé à chaque enregistrement
label=test['Y']
label=np.ravel(label)
print('Dimension des labels', label.shape)

# liste des sons de beatbox par ordre
Nomlabel=['cymbale_expiree', 'cymbale_inspiree', 'hihat_humming', 'hihat_power ferme', 'hihat_power ouvert', 'kick_humming','kick_power','rimshot_humming', 'rimshot_power', 'snare_humming', 'snare_power', 'snare_power inverse']




# Description du jeu de données 
unique, counts = np.unique(label, return_counts=True)


for i in range(unique.shape[0]):
    print('Label',unique[i],'correspond à ',Nomlabel[i],':',counts[i],'enregistrements');


# ###  Découpage de l'ensemble de données en Apprentissage et test pour les approches supervisées. 



from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(data, label, test_size=0.2, random_state=42)

print("Dimension de la base d apprentissage : ",X_train.shape)
print("Dimension de la base de test : ",X_test.shape) 


# ### Fonctions pour réaliser une table de correspondance entre 
# le label des approches non supervisées et le label réel



def retrieve_info(cluster_labels,label):
 #Associe l'étiquette la plus probable à chaque groupe dans le modèle KMeans.
 #Résultats : dictionnaire des clusters associés à chaque étiquette.

# Initialisation
  reference_labels = np.zeros((len(np.unique(cluster_labels)),1))
# Loop pour chaque label 
  for i in range(len(np.unique(cluster_labels))):
    index = np.where(cluster_labels == i,1,0)
    num = np.bincount(label[index==1]).argmax()
    reference_labels[i] = num
  return reference_labels

def correspondance(y_pred,label):
  # Correspondance entre la partition du clusterin y_pred et les classes de la vérité terrain label
  reference_labels = retrieve_info(y_pred,label)
  number_labels = np.zeros(len(y_pred))
  for i in range(len(y_pred)):
    number_labels[i] = reference_labels[y_pred[i]]
  return number_labels


# # Partie I : Classification des sons beatbox sans prétraitement 
# 
# Réaliser une classification de ces sons de beatbox par une méthode d'apprentissage supervisé et une méthode d'apprentissage non supervisé de votre choix en utilisant les codes des TP précédents.
# 
# Pour chaque résultat obtenu, calculer la matrice de confusion et  et analyser les résultats en utilisant, par exemple, l'image des signaux présenté ci-dessus pour interpréter les résultats.
# 
# ## Méthode supervisée  : 
# Indiquer quelle est la méthode supervisée et les paramètres utilisées.  Calculer la matrice de confusion associée et commentez les résultats.

from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns

# Modèle SVM
svm = SVC(kernel='rbf', C=10, gamma='scale')

# Apprentissage
svm.fit(X_train, y_train)

# Prédiction
y_pred_svm = svm.predict(X_test)
print("Accuracy SVM :", accuracy_score(y_test, y_pred_svm))


# Calcul de la matrice de confusion
cm_svm = confusion_matrix(y_test, y_pred_svm)
print("Matrice de confusion SVM - sans prétraitement :\n", cm_svm)

"""
plt.figure(figsize=(10,8))
sns.heatmap(cm_svm, annot=True, fmt="d", cmap="Blues",
            xticklabels=Nomlabel,
            yticklabels=Nomlabel)
plt.xlabel("Classe prédite")
plt.ylabel("Classe réelle")
plt.title("Matrice de confusion - SVM sans prétraitement")
plt.show()
"""
# ## Commentaires sur la méthode supervisée utilisée et les résultats :
#
# Méthode supervisée : SVM (Support Vector Machine) avec noyau RBF  
# Paramètres : C = 10, gamma = 'scale'

# Résultats :
# - L’accuracy obtenue est de 100 %, ce qui montre que les descripteurs MFCC permettent une très bonne séparation des sons de beatbox.
# - La matrice de confusion indique qu’aucune confusion n’est observée entre les classes sur l’ensemble de test.
# - Ce résultat est cohérent avec l’utilisation d’un SVM à noyau RBF, bien adapté à la séparation non linéaire de données acoustiques.


# ## Méthode non supervisée
# 
# **Rappels :** 
# - En apprentissage non supervisé, on utilise l'ensemble des données. 
# - Comme les labels ne sont pas utilisés, il faut faire une correspondance entre le numéro de la classe définie par la méthode non supervisée et le niveau réel de stress associé. Pour cela, vous utiliserez la fonction *correspondance*.
# 
# Indiquez la méthode utilisée et ses paramètres. Calculer la matrice de confusion et analyser les résutlats. 

from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=18, random_state=42, n_init=20)
y_kmeans = kmeans.fit_predict(data)

# Correspondance clusters / labels réels
y_kmeans_corr = correspondance(y_kmeans, label)
print("Accuracy K-means :", accuracy_score(label, y_kmeans_corr))

# Calcul de la matrice de confusion
cm_kmeans = confusion_matrix(label, y_kmeans_corr)
print("Matrice de confusion K-means sans pretraitement :\n", cm_kmeans)

"""
plt.figure(figsize=(10,8))
sns.heatmap(cm_kmeans, annot=True, fmt="d", cmap="Oranges",
            xticklabels=Nomlabel,
            yticklabels=Nomlabel)
plt.xlabel("Classe prédite")
plt.ylabel("Classe réelle")
plt.title("Matrice de confusion - K-means sans prétraitement")
plt.show()
"""

# ## Commentaires sur la méthode non supervisée utilisée et les résultats :
#
# Méthode non supervisée : K-means
#
# Résultats :
# - Avec n_clusters = 12, l’accuracy obtenue est de 86 %, ce qui montre une séparation partielle des sons de beatbox.
# - Une meilleure accuracy (95 %) est obtenue avec n_clusters = 18, ce qui s’explique par la création de sous-clusters pour certaines classes acoustiquement proches.
# - La matrice de confusion montre que les sons similaires restent plus difficiles à distinguer.
# - Ces résultats illustrent les limites de K-means, qui ne prend pas en compte les labels réels et dépend fortement du choix du nombre de clusters.
#


# # Partie II : Classification des sons beatbox avec prétraitement
# 
# - Réalisez maintenant une réduction de dimension par ACP. Expliquez quelle est la dimension la + intéressante.
# - Appliquez les mêmes méthodes supervisée et non supervisée réalisées en TP et commentez les paramètres choisis. 
# - Commentez les résultats. 
# 
# ## Réduction de dimension par Analyse en Composantes Principales (ACP)
# 
# Réaliser une ACP pour réduire la dimension et visualiser les données. Discuter sur le choix de la dimension.

from sklearn.decomposition import PCA

pca = PCA()
pca.fit(X_train)


# Affichage du datset
"""
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel("Nombre de composantes")
plt.ylabel("Variance expliquée cumulée")
plt.grid()
plt.show()
"""


# ## Méthode supervisée avec réduction de dimension par ACP sur l'ensemble d'apprentissage
# Après avoir réalisé une ACP sur l'ensemble d'apprentissage pour réduire la dimension, visualiser les données
# puis projeter les données de l'ensemble de test dans la base de l'ACP.
# 
# 
pca = PCA(n_components=10)

X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

svm_pca = SVC(kernel='rbf', C=10, gamma='scale')
svm_pca.fit(X_train_pca, y_train)

y_pred_pca = svm_pca.predict(X_test_pca)
print("Accuracy SVM + ACP :", accuracy_score(y_test, y_pred_pca))


# Calcul matrice de confusion
cm_svm_pca = confusion_matrix(y_test, y_pred_pca)
print("Matrice de confusion SVM + ACP :\n", cm_svm_pca)

# ## Commentaires sur la méthode supervisée utilisée et les résultats :
# Méthode supervisée : SVM avec noyau RBF après réduction de dimension par ACP
#
# Résultats :
# - L’accuracy varie selon le nombre de composantes principales retenues.
# - Une baisse de performance est observée avec peu de composantes (92 % pour n_components = 6), due à une perte d’information discriminante.
# - Un bon compromis est atteint avec n_components = 7 (95 %).
# - Avec n_components = 10, l’accuracy atteint à nouveau 100 %, ce qui correspond à une représentation proche de l’espace MFCC initial.
# - Ces résultats montrent que l’ACP n’améliore pas systématiquement la classification lorsque la dimension initiale est déjà faible.
#


# 
# ## Méthode non supervisée avec réduction de dimension par ACP sur l'ensemble des données 
# 
# Réaliser une ACP sur l'ensemble des données et indiquer quelle est la méthode supervisée de votre choix et calculer la matrice de confusion associée (confusion_matrix) et le score de performance (accuracy_score)


pca_all = PCA(n_components=6)
data_pca = pca_all.fit_transform(data)

kmeans_pca = KMeans(n_clusters=17, random_state=42, n_init=20)
y_kmeans_pca = kmeans_pca.fit_predict(data_pca)

y_kmeans_pca_corr = correspondance(y_kmeans_pca, label)

print("Accuracy K-means + ACP :", accuracy_score(label, y_kmeans_pca_corr))

# Calcul de la matrice de confusion
cm_kmeans_pca = confusion_matrix(label, y_kmeans_pca_corr)
print("Matrice de confusion K-means + ACP :\n", cm_kmeans_pca)


# ## Commentaires sur la méthode non supervisée utilisée et les résultats :
# Méthode non supervisée : K-means après réduction de dimension par ACP

# Résultats :
# - Après ACP, l’accuracy est de 74 % avec n_clusters = 12 et atteint 87 % avec n_clusters = 17.
# - La réduction de dimension dégrade globalement les performances de K-means, car elle modifie la structure géométrique des données.
# - La matrice de confusion montre davantage de confusions entre les sons acoustiquement proches.
# - Ces résultats confirment que l’ACP n’est pas toujours bénéfique pour les méthodes non supervisées basées sur les distances.


