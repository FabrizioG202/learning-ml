#set page(columns: 2)
#set heading(numbering: "1.")

#place(
  top + center,
  scope: "parent",
  float: true,
  [
    #divider()
    #title[A Deep Learning based Basecaller for Nanopore Sequencing Data]
    #align(center)[ Fabrizio Guidotti (#link("mailto:fabrizio.guidotti4@studio.unibo.it"))]
    #divider()
  ],
)



= Introduction
Third generation sequencing (TGS) has been the cornerstone of a revolution in genomics. When compared with Next Generation Sequencing (NGS), the set of techonlogies which predates it, it has several advantages. Among these, of particular note, read lengths that are an order of magnitude longer and the possibility of directly detecting epigenetic modifiations on natrive DNA @third_gen_seq. TGS technologies can be divided into three major categories @third_gen_seq2:
- Microscopy-based, where individual DNA molecules are imaged directly.
- Nanopore-based sequecning, where a single molecule of DNA is threaded through a nanopore to produce variation in electrical currents across a membrane.
- Polymerase-based, where the enzyme is observed as it synthetizes a single molecule of DNA

In this work, we focus on the second category, and, within it, Oxford Nanopore Sequencing.

A Basecaller is a piece of software which can translate the raw electrical current signals into nucleotide sequences. One of the most prevalent basecallers is Bonito @bonito, which is based on a deep learning model implemented in PyTorch. A generally faster architecture and slightly more accurate version of Bonito was also recently presented @fast_bonito.

= Data and Methods

== Raw Data Format
We downloaded the training dataset for bonito 10.4.1, which contains data for a million read chunks.
Bonito's training data contains three items:
- _Chunk data_: Normalized ionic current across a fixed 5000-timesteps window. The selected dataset contains 1 million chunks. Thus, the array has a shape of `(1000000, 5000)`. An example chunk is shown in figure @chunk
- _Reference seqeuence_: The corresponding known sequence for each chunk, encoded into integer using the standard encoding of (1=A, 2=C, 3=G, 4=T, 0=padding) padded to a fixed length of 500.
- _Reference length_: The actual length of each sequence, excluding ending padding.


#figure(
  image(".images/current.svg", width: 100%),
  caption: [
    First 500 timesteps of an example chunk of data. As can be seen, the data is already normalized. Peaks and valleys can be discerned in the shape of the data. This "structure" is what allows a basecaller to infer the underlying sequence.
  ],
)<chunk>

The data does not contain information about the biological origin of the reads, and we know data leakage might occurr if chunks originating from the same run end up in both the test and train datasets, leading to an over-optimistic test performance. However, having no additonal information on the origin of reads prevents us from accounting for this possibility.

== Preliminary data analysis
The distribution of sequence lengths in the whole dataset is shown in figure @ref_lengths. We can see how the lengths of the reference sequences are hard-capped at 500 nucleotides, with a mean length of 420 and a minimum of around 300 nucleotides.

#figure(
  image(".images/reference_lengths.svg", width: 100%),
  caption: [
    Distribution of reference sequence lengths over the whole dataset.
  ],
)<ref_lengths>

Nucleotide composition of the reference sequences is shown in figure @composition.

#figure(
  image(".images/nucleotide_composition.svg", width: 100%),
  caption: [
    Nucleotide composition for the whole dataset.
  ],
)<composition>

= Model Structure
The general model architecture comprises three sequential one-dimensional convolutional layers, with progressively increasing numbers of output channels. Each convolutional layer is followed by a Batch Normalization layer and a SiLU (swish) activation function (the same used in Bonito).

The resulting features are pased to a bidirectional (see @hyperparameter) Long Short-Term Memory (LSTM) network, consisting of either one or two stacked layers depending on the architecture (for more information, see @hyperparameter.

Output from the network is then fed into a fully connected linear layer which produces five logits (blank, A, C, G and T) for each timestep.

== CTC Loss
As the loss function, we used `pytorch`'s `CTCLoss`. This loss function wllows training a sequence-to-sequence model without knowing the exact alignment between the input signal and the target sequence. This is a necessary feature to us since we only have access to the raw sequence data for each chunk, with no information about the correspondance between signal samples and individual nucleotides.



= Hyperparameter Tuning
<hyperparameter>

We ran 2 sets of tests to select:
- A model size. Different models structures are reported in @model_structures and run results are reported in @model_size_selection.
- The value of Learning Rate (lr). Results are reported in @lr_selection.

The metric used for comparison was the average Character Error Rate (CER) computed on the sequences from the validation set.
Due to complexity constraints and long training times, all tests were ran for a maximum of 100 epochs (with early stopping and a patience of $10$) on a dataset size of $10000$, with a train, validation and test split of 80%, 5% and 15% respectively. Entries for this dataset were randomly sampled from the whole $1$ million entry dataset.

#place(
  top + center,
  scope: "parent",
  float: true,
  [#figure(
    table(
      columns: (1fr, 1fr, 1fr, 1fr, 1fr),
      align: center,
      inset: 8pt,
      table.header([*Model*], [*CNN channels*], [*CNN kernels*], [*LSTM hidden size*], [*LSTM layers*]),
      [Small], [(16, 32, 64)], [(15, 15, 15)], [128], [1],
      [Medium], [(32, 64, 128)], [(15, 15, 15)], [256], [2],
      [Large], [(32, 64, 128)], [(15, 21, 31)], [256], [2],
    ),
    caption: [
      Model structures used for model size selection runs
    ],
  )<model_structures>],
)

#figure(
  table(
    columns: (1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center),
    inset: 8pt,
    table.header([*Model*], [*Validation CER*], [*Training time*], [*Early stopping epoch*]),
    [Small], [0.2083], [00:31:20], [—],
    [*Medium*], [0.1634], [01:51:39], [60],
    [Large], [0.1719], [01:42:08], [55],
  ),
  caption: [
    Results of Model selection runs. Medium achieved the smallest CER and was selected for downstram tests.
  ],
)<model_size_selection>

#figure(
  table(
    columns: (1fr, 1fr, 1fr, 1fr),
    align: (center, center, center, center),
    inset: 8pt,
    table.header([*Learning rate*], [*Validation CER*], [*Training time*], [*Early stopping epoch*]),
    [*0.001*], [0.1600], [01:15:33], [41],
    [0.0005], [0.1603], [01:48:30], [59],
    [0.0001], [0.2121], [03:04:52], [—],
  ),
  caption: [
    Results of Learning Rate selection runs. 0.001 achieved the smallest CER. The learning rate tests were performed on the medium model. It is worth noting that the smaller the learning rate, the more epochs were needed for convergence. This means that a value of $0.0001$ might have reached lower CER, but would have done so in a much higher number of epochs, which, due to training time constraints, we wanted to keep low.
  ],
)<lr_selection>

The _Medium_ model was selected, and used to run the learning rate selection, which yielded an optimal value of $0.001$.

= Final Training
The selected model architecture was trained on a maximum of $2500$ epochs (with early stopping and a patience of $10$). Training was performed on a mid-range machine (i7-7700K, GTX 1080) and took approximately XX:XX total. Due to complexity constraints, the training dataset was a random $100000$ entries selection from the full original bonito training dataset,
The model achieved an accuracy of XX:XX%. The full bonito implementation achieved a median accuracy of 96.98% @bonito while the fast reimplementation @fast_bonito achieved a slightly higher 97.18%. It is worth noting that both had lower computational constraints, with access to state of the ART GPUs and NPUs (NVIDIA v100)

= Future Directions
The model, as its currently organized, is flexible and can be retrained on different datasets, including modified bases, such as 5mc, 6ma or 4mc. The code could be adapted easily to fit this new scenario, only requiring a slightly bigger model, as we currently produce 5 logits (4 unmofied bases and a blank state) for each timestep.

Moreover, following Bonito's Architecture (#link("https://github.com/nanoporetech/bonito/blob/master/bonito/crf/model.py")[Implementation]) our CTC formulation can be replaced with a CTC-CRF model to better model dependencies between neighbouring bases.

= LLM Disclosure
LLMs were used during the research phase, but every line of code in the `src` folder (excluding the `vendor` subfolder) and the report was written entirely by me.

#bibliography("basecaller.bib")
