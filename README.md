# Customer Churn Prediction (Random Forest)

Projekt predykcji odejść klientów (*churn*) w sektorze telekomunikacyjnym zrealizowany w **Pythonie (Google Colab)**. Obejmuje pełny proces analityczny: od eksploracji danych (EDA) i wykrywania ukrytych braków, przez inżynierię i selekcję cech, aż po budowę modelu klasyfikacyjnego **Random Forest** oraz przekłożenie metryk na konkretne rekomendacje biznesowe.

Zbiór danych (`Customer-Churn.csv`) liczył pierwotnie **7 043 obserwacje i 21 kolumn**, a po oczyszczeniu i przygotowaniu cech do modelowania trafiło **7 032 klientów** (26 cech wejściowych + zmienna docelowa `Churn`).

---

## Kluczowe wyniki modelu (zbiór testowy: 1 407 klientów)

Model `RandomForestClassifier` (`n_estimators=100`, `class_weight='balanced'`, podział 80/20 ze stratyfikacją `stratify=y`) osiągnął następujące rezultaty:

| Klasa / Zbiorczo | Precision | Recall | F1-score | Liczebność (`support`) |
| :--- | :---: | :---: | :---: | :---: |
| **`0.0` (klient pozostaje)** | `0,83` | `0,89` | `0,86` | `1 033` |
| **`1.0` (klient odchodzi / churn)** | `0,62` | `0,49` | `0,55` | `374` |
| **Macro avg** | `0,72` | `0,69` | `0,70` | `1 407` |
| **Weighted avg** | `0,77` | `0,78` | `0,78` | `1 407` |

* **Ogólna dokładność (Accuracy):** **`78,4%`** (poprawna klasyfikacja niemal 8 na 10 klientów).

### Macierz błędu (Confusion Matrix)

| Rzeczywistość \ Predykcja | Przewidziano brak odejścia (`0`) | Przewidziano odejście (`1`) |
| :--- | :---: | :---: |
| **Klient pozostał (`0`)** | **`918`** (True Negatives) | `115` (False Positives - fałszywe alarmy) |
| **Klient odszedł (`1`)** | `189` (False Negatives - przeoczone odejścia) | **`185`** (True Positives - trafione odejścia) |

> **Wniosek biznesowy:** W telekomunikacji utrata abonenta (utracony LTV + koszt pozyskania nowego CAC) jest znacznie droższa niż przyznanie drobnej oferty utrzymaniowej lojalnemu klientowi. Wynik `Recall = 49%` dla klasy `1.0` oznacza, że przy domyślnym progu `50%` model jest zbyt ostrożny - priorytetem kolejnej iteracji powinno być **obniżenie progu decyzyjnego (np. do `30–35%`)**, aby wychwycić większą część uciekających klientów.

---

## Profil klienta najbardziej zagrożonego odejściem

Na podstawie analizy korelacji ze zmienną `Churn` najwyższe ryzyko rezygnacji dotyczy:
* **nowych klientów** (krótki staż / `tenure`),
* **posiadaczy umów miesięcznych** (`Month-to-month`, brak długoterminowego zobowiązania),
* **użytkowników światłowodu i drogich pakietów** (`InternetService_Fiber optic`, wysokie `MonthlyCharges`),
* **osób opłacających rachunki czekiem elektronicznym** (`PaymentMethod_Electronic check`).

---

## Selekcja zmiennych (analiza korelacji z `Churn`)

Po kodowaniu zmiennej docelowej (`Yes` → `1`, `No` → `0`) i transformacji zmiennych kategorycznych metodą One-Hot Encoding (`pd.get_dummies(df, drop_first=True)`, łącznie `31` kolumn) zbadano korelację liniową wszystkich cech z `Churn`.

### TOP 5 czynników zwiększających ryzyko odejścia

| Cecha | Korelacja (`r`) |
| :--- | :---: |
| `InternetService_Fiber optic` | `+0,307` |
| `PaymentMethod_Electronic check` | `+0,301` |
| `MonthlyCharges` | `+0,193` |
| `PaperlessBilling_Yes` | `+0,191` |
| `SeniorCitizen` | `+0,151` |

### TOP 5 czynników chroniących przed odejściem

| Cecha | Korelacja (`r`) |
| :--- | :---: |
| `tenure` | `-0,354` |
| `Contract_Two year` | `-0,302` |
| `DeviceProtection_No internet service` | `-0,228` |
| `StreamingMovies_No internet service` | `-0,228` |
| `TechSupport_No internet service` | `-0,228` |

### Odrzucone zmienne (`-0,05 < r < 0,05`)

Aby ograniczyć szum informacyjny (zasada parsymonii modelu), usunięto `4` najsłabsze kolumny - docelowy zbiór `df_final` liczy **`27` kolumn**:
* `MultipleLines_Yes` (`+0,040`)
* `PhoneService_Yes` (`+0,012`)
* `gender_Male` (`-0,009`)
* `MultipleLines_No phone service` (`-0,012`)

---

## Przebieg projektu (etapy w notatniku)

1. **Analiza eksploracyjna danych (EDA):** sprawdzenie wymiarów (`7 043 × 21`), typów zmiennych (`df.info()`), statystyk opisowych (`df.describe()`) oraz uruchomienie pętli wykrywającej ukryte braki tekstowe (spacje). Zdiagnozowano **`11` spacji** w kolumnie `TotalCharges` (< 0,2% zbioru), przez które była ona zapisana jako `object`, a także nieistotny predykcyjnie identyfikator `customerID`.
2. **Czyszczenie i przygotowanie danych:** zamiana spacji na `NaN`, konwersja `TotalCharges` do typu numerycznego (`pd.to_numeric`), usunięcie `11` niekompletnych wierszy oraz kolumny `customerID` (wymiar: `7 032 × 20`), następnie kodowanie binarne `Churn` oraz One-Hot Encoding (`drop_first=True` - wymiar: `7 032 × 31`).
3. **Wybór zmiennych:** ocena korelacji z `Churn` i odrzucenie 4 zmiennych o `|r| < 0,05` (wymiar finalny: `7 032 × 27`).
4. **Modelowanie:** podział 80/20 ze stratyfikacją (`random_state=42`), trening `RandomForestClassifier` z `class_weight='balanced'`.
5. **Ocena skuteczności:** analiza `Accuracy`, `Precision`, `Recall`, `F1-score` oraz macierzy błędu pod kątem kosztów błędów `FP` i `FN`.
6. **Wnioski i rekomendacje biznesowe:** konkretny plan działań retencyjnych i kierunku rozwoju modelu.

---

## Rekomendacje biznesowe

* **Migracja umów (`Month-to-month` → czas określony):** ukierunkowane kampanie retencyjne dla grupy ryzyka (np. rabat na pierwsze 3 miesiące lub szybszy pakiet w zamian za umowę roczną/dwuletnią).
* **Audyt usługi światłowodowej (`Fiber optic`):** badanie satysfakcji (NPS) w celu ustalenia, czy przyczyną rezygnacji są kwestie techniczne/awaryjność, obsługa klienta, czy presja cenowa konkurencji.
* **Wzmocniony onboarding nowych klientów:** program opieki po starcie umowy (np. kontakt konsultanta po pierwszym tygodniu), ograniczający odpływ na wczesnym etapie (`tenure`).
* **Zachęty do płatności automatycznych:** drobny rabat do abonamentu (np. `-5 zł`) za przejście z czeku elektronicznego na automatyczną płatność kartą.
* **Dalszy rozwój modelu ML:** obniżenie progu decyzyjnego klasyfikatora (np. z `50%` na `30–35%`), aby istotnie zwiększyć `Recall` dla klasy klientów odchodzących.

---

## Narzędzia i technologie

* **Język i środowisko:** Python, Google Colab
* **Analiza i czyszczenie danych:** `pandas`, `numpy`
* **Uczenie maszynowe i metryki:** `scikit-learn` (`train_test_split`, `RandomForestClassifier`, `accuracy_score`, `classification_report`, `confusion_matrix`)

---

## Struktura repozytorium

* `notebook/Practical_Challenge_1_Customer_Churn_Prediction.ipynb` - pełny notatnik Colab z kodem, wynikami i komentarzami biznesowymi dla wszystkich 6 etapów
