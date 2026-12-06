# HoReCo-Sentence-Segmentation
This GitHub repository contains the code for sentence segmentation of the HoReCo Dataset.
This project aimed to automatically split sign language videos into sentences by predicting the sentence boundaries, using body and hand poses and the lengths of sentences.

## Setup
The following files are included:
- **Get_features:** Includes the code for loading the pose files, centering and scaling them on the shoulders, keeping the upper body and both hands, and resampling to 25 FPS. The features are cached as .npz files.
- **Train_TCN:** Includes the code for training a TCN (Bai et al., 2018) that predicts for every frame how likely it is a sentence boundary. It uses the sentence boundaries from hand-reviewed ELAN files and 5-fold cross-validation, and it saves one model per fold.
- **Predict_TCN:** Includes the code for predicting the boundaries of new videos. It averages the models, then uses the number of sentences and the number of words per sentence in the transcript to choose the final cuts, and it writes the result to an ELAN file.

## Usage
1. `python get_features.py` to build the feature files.
2. `python train_TCN.py` to train the models.
3. `python predict_TCN.py 12 15` to predict specific videos. Without numbers it picks one new video, and with `--all` it predicts all new videos.

## Data
The data used for this project was the NGT, VGT and LSE data from the XSL-HoReCo Dataset (De Sisto et al., 2024).

## References
- Bai, S., Kolter, J. Z., & Koltun, V. (2018). An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling
- De Sisto, M., Vandeghinste, V., Brosens, C., Vermeerbergen, M., & Shterionov, D. (2024). XSL-HoReCo and GoSt-ParC-Sign: Two New Signed Language - Written Language Parallel Corpora. In Selected papers from the CLARIN Annual Conference 2023 (pp. 23–33). Linköping University Electronic Press.
