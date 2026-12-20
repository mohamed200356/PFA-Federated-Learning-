# Rapport PFA — ENIAD Berkane — Code LaTeX complet

Architecture Sécurisée d'Active Directory intégrant Federated Learning et
Secure Aggregation pour la Protection des Données.

**73 pages, 6 chapitres. Toutes les figures utilisent désormais TES captures
originales** (extraites de `rapport_scrrens (1)`). Le rapport compile tel quel.

---

## 1. Compilation (MiKTeX, dans ce dossier)

    pdflatex main.tex
    bibtex   main
    pdflatex main.tex
    pdflatex main.tex

Moteur : pdflatex + bibtex (PAS biber), déjà configuré dans main.tex.
MiKTeX installera automatiquement les paquets manquants (fontawesome5,
pifont, tcolorbox, titlesec, tocloft, biblatex, biblatex-ieee, lmodern...).
Le résultat est main.pdf (un main.pdf déjà compilé est fourni).

---

## 2. Structure

    main.tex        <- fichier principal (à compiler)
    cover.tex       <- couverture (3 étudiants + jury)
    acknowledgements_abstract.tex
    toc_lists.tex   <- sommaire, listes, acronymes
    introduction.tex
    chapter1.tex    <- État de l'art
    chapter2.tex    <- Infrastructure AD
    chapter3.tex    <- Implémentation FL
    chapter4.tex    <- Attaques FL + Secure Aggregation (validation SecAgg+ incluse)
    chapter5.tex    <- Détection en temps réel
    chapter6.tex    <- Attaques classiques sur AD + durcissement   (NOUVEAU)
    conclusion.tex / appendix.tex / references.tex / references.bib
    logo-eniad.png / logo-ump.png
    figs/           <- toutes les captures (tes originaux)

---

## 3. Figures (figs/)

Tous les \includegraphics pointent vers figs/ (via \graphicspath).
Les figures composées utilisent des sous-figures avec suffixes _a, _b, _c, _d
(ex. fig2-22_a..._d = FL-Policy, fig2-14_a/_b/_c = config FL-ROOT-CA).

Trois figures seulement restent des découpes du PDF d'origine (aucune
capture séparée dans le zip) : fig2-1 (inventaire ESXi), fig2-2 (vSwitch),
fig2-23 (validation RADIUS). Remplace-les si tu as mieux, même nom de fichier.

Pour remplacer une figure : écrase le fichier dans figs/ en gardant le même nom.

---

## 4. Ajouts par rapport au PDF d'origine

- Chapitre 4 complété : Phase 4.6 (SecAgg+ testé) et Phase 4.7 (rejeu des
  attaques -> fuite neutralisée).
- Chapitre 5 (nouveau) : détecteur temps réel, attaque Kali, détection live.
- Chapitre 6 (nouveau) : BloodHound, Pass-the-Hash, AS-REP, Kerberoasting,
  LLMNR, ESC8/Golden Ticket + durcissement (DNSSEC, Tier Model).

Le dossier AttaquesAD contenait beaucoup plus de captures (variantes + étapes
de hardening détaillées). J'ai retenu 2 captures représentatives par scénario
pour garder le rapport lisible. Dis-moi si tu veux en intégrer davantage.

---

## 5. À personnaliser avant la soutenance

- \pfaDefenseDate dans main.tex
- noms des examinateurs (Pr. [Examinateur 1/2]) dans cover.tex
