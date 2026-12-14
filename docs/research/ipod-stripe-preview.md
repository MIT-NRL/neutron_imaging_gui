# Selected-row stripe comparison on the binned iPod

The Prepare stripe preview ran on the November iPod audit checkpoint. It used all 96 selected angles, a 284 × 284 detector at 16 × 16 binning, and normalized transmission with no prior stripe removal. Prepared detector row 50 covers native rows 800–815. The FBP previews held the center at 143.480 prepared px and modeled a roll of +0.3994°. LEAP requested only prepared detector rows 43–56 for the padded slice. Both filters used the same input and reconstruction settings.

![Unfiltered, Vo combined and BM3D streak sinograms and FBP slices with shared levels, signed slice differences and residual column profiles](ipod-stripe-preview.png)

| Method | Transmission change RMS | Column residual RMS | Nonpositive samples |
| --- | ---: | ---: | ---: |
| Unfiltered | 0 | 0.011738 | 0 |
| Vo combined, large/small windows 21/7, SNR 3 | 0.024402 | 0.000292 | 0 |
| BM3D streak, noise sigma 0.08 | 0.035865 | 0.000243 | 0 |

The residual profile takes the median over projection angles and subtracts a nine-column running median. A low value indicates less narrow column structure and can also reflect lost specimen detail. BM3D streak gives the smaller column residual on this row, while its difference image and reconstructed slice show larger changes to the casing and interior features. The acquired scan has no reference image for ranking those changes. At heavier binning, review the reconstruction and the removed signal before adopting a setting.

For this dataset the two candidates read the same 14 detector rows once per comparison, using the full set of selected angles. Both repeated unfiltered reconstructions agreed exactly. The script reads the normalized checkpoint and writes the figure only. [Reproduction script](../validation/ipod_stripe_preview.py) · [Audit dataset and geometry](../tomography-validation.md)

The Prepare panel below compares **Sorting** with a 21-column window against **BM3D streak** with noise sigma 0.08 on the same detector row. It shows the linked sinograms and their signed difference across all 96 selected angles. The applied method still reads **None** while both candidates are being tested. Selecting **Use A settings** or **Use B settings** adopts one for the full preparation.

![Tomography Prepare GUI showing Sorting and BM3D streak sinograms and their signed difference on the binned iPod](ipod-prepare-panel.png)
