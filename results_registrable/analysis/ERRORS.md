# Error analysis (test set, seed 42, threshold 0.5)

## Input: `strip`

| Model | False negatives (missed phishing) | False positives (flagged legit) |
|---|---|---|
| TF-IDF + LR | 2,703 of 13,335 (20.3%) | 789 of 20,259 (3.9%) |
| CharCNN | 2,692 of 13,335 (20.2%) | 593 of 20,259 (2.9%) |
| BiLSTM | 2,780 of 13,335 (20.8%) | 463 of 20,259 (2.3%) |
| Transformer | 3,107 of 13,335 (23.3%) | 528 of 20,259 (2.6%) |

**Phishing miss rate by URL trait** (share of phishing URLs with the trait that the model misses):

| Trait | Phishing URLs | TF-IDF + LR | CharCNN | BiLSTM | Transformer |
|---|---|---|---|---|---|
| ends in .com | 5,504 | 31.2% | 31.4% | 32.3% | 36.1% |
| has digit | 5,867 | 3.0% | 2.0% | 2.3% | 2.8% |
| has hyphen | 4,594 | 5.0% | 4.6% | 5.0% | 6.4% |
| has path or query | 3,319 | 0.1% | 0.0% | 0.0% | 0.0% |
| long (> 40 chars) | 2,845 | 0.0% | 0.0% | 0.0% | 0.0% |

**Phishing URLs missed by every model:** 2,102. Examples:

- `ja-fc.or.jp`
- `d-n-s.org.uk`
- `nro.gov.sd`
- `salisburypride.co.uk`
- `tweb.co.uk`
- `mod.gov.in`
- `shema.co.il`
- `locallywhitstable.co.uk`
- `watchesofswitzerland.eu`
- `dee.ca`

### TF-IDF + LR: most confident mistakes

| Missed phishing URL | p(phishing) | Flagged legitimate URL | p(phishing) |
|---|---|---|---|
| `ja-fc.or.jp` | 0.001 | `smartdnsproxy.com` | 0.993 |
| `co.be` | 0.001 | `rebt.ws` | 0.986 |
| `d-n-s.org.uk` | 0.001 | `statdns.com` | 0.976 |
| `nro.gov.sd` | 0.001 | `pho.to` | 0.974 |
| `salisburypride.co.uk` | 0.002 | `smtp.com` | 0.970 |
| `tweb.co.uk` | 0.002 | `rummygo.live` | 0.970 |
| `mod.gov.in` | 0.002 | `fixitservice.in` | 0.969 |
| `shema.co.il` | 0.002 | `servmask.com` | 0.965 |
| `locallywhitstable.co.uk` | 0.002 | `dmbi.online` | 0.959 |
| `watchesofswitzerland.eu` | 0.003 | `imypool.kr` | 0.959 |

### CharCNN: most confident mistakes

| Missed phishing URL | p(phishing) | Flagged legitimate URL | p(phishing) |
|---|---|---|---|
| `ja-fc.or.jp` | 0.001 | `probloggertips.xyz` | 0.994 |
| `characterthelight.jp` | 0.002 | `4399en.com` | 0.989 |
| `nro.gov.sd` | 0.002 | `cushman.txtsv.com` | 0.986 |
| `gnf.fi` | 0.003 | `goncharov.xyz` | 0.985 |
| `mod.gov.in` | 0.004 | `3331.jp` | 0.983 |
| `manniondrilling.com.au` | 0.004 | `smartdnsproxy.com` | 0.982 |
| `garforthvilla.co.uk` | 0.005 | `1888pressrelease.com` | 0.979 |
| `growyourownteacher.co.uk` | 0.005 | `acewallet.finance` | 0.979 |
| `salisburypride.co.uk` | 0.005 | `365typo.com` | 0.975 |
| `thewhistleblowers.org` | 0.005 | `roundtrip.ga` | 0.974 |

### BiLSTM: most confident mistakes

| Missed phishing URL | p(phishing) | Flagged legitimate URL | p(phishing) |
|---|---|---|---|
| `ja-fc.or.jp` | 0.001 | `youhadmeatwoof.boutique` | 1.000 |
| `lawfoundation.on.ca` | 0.001 | `maxwell.vrac.puc-rio.br` | 1.000 |
| `mod.gov.in` | 0.001 | `sealegacy.blue-search.org` | 1.000 |
| `grussalg.dk` | 0.003 | `builder.latuapp.com` | 1.000 |
| `ffval.hr` | 0.004 | `spartacus.ausxip.com` | 1.000 |
| `saunaundbad.de` | 0.004 | `meetbol.chikkahub.com` | 1.000 |
| `mamagaya.fr` | 0.004 | `kanji.koohii.com` | 1.000 |
| `lewiscounsel.com.au` | 0.004 | `cushman.txtsv.com` | 1.000 |
| `shema.co.il` | 0.004 | `963wdvd.com` | 0.999 |
| `nomartung.org` | 0.005 | `frackcheckwv.net` | 0.999 |

### Transformer: most confident mistakes

| Missed phishing URL | p(phishing) | Flagged legitimate URL | p(phishing) |
|---|---|---|---|
| `characterthelight.jp` | 0.001 | `copines-mamans-et-femmes-tres-actives.com` | 0.999 |
| `tweb.co.uk` | 0.004 | `bc.vc` | 0.999 |
| `actld.org.tw` | 0.005 | `app.ciaoz2u.com` | 0.999 |
| `pham.duchieu.de` | 0.005 | `builder.latuapp.com` | 0.998 |
| `wangluojiumingjingli.org` | 0.006 | `label.glitterhouse.com` | 0.998 |
| `juicedmarketing.co.uk` | 0.006 | `pomodoro.museidelcibo.it` | 0.997 |
| `nro.gov.sd` | 0.007 | `xandranash.ka-bamba.com` | 0.997 |
| `plet.dk` | 0.007 | `escolaparapais.opee.com.br` | 0.996 |
| `ja-fc.or.jp` | 0.007 | `st-peters.school.nz` | 0.996 |
| `houstondermsociety.org` | 0.007 | `arthroscopysportsmedicineandrehabilitation.org` | 0.996 |

## Input: `host`

| Model | False negatives (missed phishing) | False positives (flagged legit) |
|---|---|---|
| TF-IDF + LR | 3,513 of 13,335 (26.3%) | 1,280 of 20,259 (6.3%) |
| CharCNN | 3,605 of 13,335 (27.0%) | 984 of 20,259 (4.9%) |
| BiLSTM | 3,628 of 13,335 (27.2%) | 812 of 20,259 (4.0%) |
| Transformer | 4,345 of 13,335 (32.6%) | 732 of 20,259 (3.6%) |

**Phishing miss rate by URL trait** (share of phishing URLs with the trait that the model misses):

| Trait | Phishing URLs | TF-IDF + LR | CharCNN | BiLSTM | Transformer |
|---|---|---|---|---|---|
| ends in .com | 5,505 | 40.7% | 44.2% | 42.8% | 48.7% |
| has digit | 4,851 | 4.7% | 3.1% | 3.1% | 4.1% |
| has hyphen | 4,058 | 7.1% | 7.6% | 6.9% | 10.1% |
| has path or query | 0 | 0.0% | 0.0% | 0.0% | 0.0% |
| long (> 40 chars) | 1,165 | 3.9% | 1.1% | 0.0% | 0.0% |

**Phishing URLs missed by every model:** 2,401. Examples:

- `tsukuru.co.jp`
- `salisburypride.co.uk`
- `rootsandfoundations.com`
- `foodresorts.com`
- `mod.gov.in`
- `ja-fc.or.jp`
- `fluttergirl.com`
- `bothrootsandwings.com`
- `thewhistleblowers.org`
- `orixon.org`

### TF-IDF + LR: most confident mistakes

| Missed phishing URL | p(phishing) | Flagged legitimate URL | p(phishing) |
|---|---|---|---|
| `tsukuru.co.jp` | 0.001 | `smartdnsproxy.com` | 0.998 |
| `salisburypride.co.uk` | 0.002 | `pho.to` | 0.989 |
| `rootsandfoundations.com` | 0.002 | `omegla.xyz` | 0.988 |
| `rootsandfoundations.com` | 0.002 | `probloggertips.xyz` | 0.985 |
| `rootsandfoundations.com` | 0.002 | `saver.su` | 0.983 |
| `rootsandfoundations.com` | 0.002 | `servmask.com` | 0.981 |
| `rootsandfoundations.com` | 0.002 | `binasss.sa.cr` | 0.979 |
| `rootsandfoundations.com` | 0.002 | `rebt.ws` | 0.978 |
| `rootsandfoundations.com` | 0.002 | `rummygo.live` | 0.977 |
| `co.be` | 0.002 | `imypool.kr` | 0.975 |

### CharCNN: most confident mistakes

| Missed phishing URL | p(phishing) | Flagged legitimate URL | p(phishing) |
|---|---|---|---|
| `mod.gov.in` | 0.002 | `acewallet.finance` | 0.999 |
| `ja-fc.or.jp` | 0.007 | `3331.jp` | 0.988 |
| `psiq.org` | 0.009 | `probloggertips.xyz` | 0.986 |
| `locallywhitstable.co.uk` | 0.010 | `roundtrip.ga` | 0.985 |
| `staticmemoriesphotography.ca` | 0.011 | `1888pressrelease.com` | 0.985 |
| `staticmemoriesphotography.ca` | 0.011 | `alz.life` | 0.983 |
| `ffval.hr` | 0.011 | `prestigevenuesandevents.sodexo.com` | 0.981 |
| `garforthvilla.co.uk` | 0.011 | `bridgeaccess.life` | 0.977 |
| `tsukuru.co.jp` | 0.012 | `4399en.com` | 0.973 |
| `thewhistleblowers.org` | 0.012 | `963wdvd.com` | 0.973 |

### BiLSTM: most confident mistakes

| Missed phishing URL | p(phishing) | Flagged legitimate URL | p(phishing) |
|---|---|---|---|
| `lawfoundation.on.ca` | 0.006 | `xandranash.ka-bamba.com` | 0.996 |
| `ja-fc.or.jp` | 0.007 | `medievalist.globalfolio.net` | 0.996 |
| `mod.gov.in` | 0.009 | `youhadmeatwoof.boutique` | 0.996 |
| `swisscom.her.jp` | 0.010 | `label.glitterhouse.com` | 0.995 |
| `gnf.fi` | 0.014 | `shoponline.pfot.com` | 0.994 |
| `staticmemoriesphotography.ca` | 0.014 | `spartacus.ausxip.com` | 0.992 |
| `staticmemoriesphotography.ca` | 0.014 | `labs.geody.com` | 0.991 |
| `characterthelight.jp` | 0.015 | `app.ciaoz2u.com` | 0.989 |
| `tsukuru.co.jp` | 0.016 | `tinycurl.co` | 0.989 |
| `grussalg.dk` | 0.016 | `y8.com` | 0.987 |

### Transformer: most confident mistakes

| Missed phishing URL | p(phishing) | Flagged legitimate URL | p(phishing) |
|---|---|---|---|
| `mail.emga.co.uk` | 0.003 | `st-margaretmarys.manchester.sch.uk` | 1.000 |
| `ccpz.ui.edu.ng` | 0.004 | `waterworks.metro.tokyo.lg.jp` | 1.000 |
| `ccpz.ui.edu.ng` | 0.004 | `6d.fi` | 1.000 |
| `tsukuru.co.jp` | 0.004 | `gopass.pw` | 0.999 |
| `locallywhitstable.co.uk` | 0.004 | `arthroscopysportsmedicineandrehabilitation.org` | 0.999 |
| `pmhomeandgarden.co.uk` | 0.005 | `copines-mamans-et-femmes-tres-actives.com` | 0.999 |
| `nro.gov.sd` | 0.005 | `municipalite.ange-gardien.qc.ca` | 0.999 |
| `juicedmarketing.co.uk` | 0.006 | `fukushihoken.metro.tokyo.lg.jp` | 0.999 |
| `garforthvilla.co.uk` | 0.006 | `963wdvd.com` | 0.999 |
| `lavauk.co.uk` | 0.006 | `nt.am` | 0.999 |

