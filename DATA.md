# FMA Small — Data Exploration

## Genre counts

| Genre | Tracks |
|---|---:|
| Electronic | 1,000 |
| Experimental | 1,000 |
| Folk | 1,000 |
| Hip-Hop | 1,000 |
| Instrumental | 1,000 |
| International | 1,000 |
| Pop | 1,000 |
| Rock | 1,000 |
| **Total** | **8,000** |

## Split counts

| Split | Tracks |
|---|---:|
| training | 6,400 |
| validation | 800 |
| test | 800 |
| **Total** | **8,000** |

## Tag coverage and top tags

| Metric | Value |
|---|---:|
| Tracks with at least one tag | 1,361 / 8,000 (17.01%) |
| Tracks with no tags | 6,639 / 8,000 (82.99%) |

### Top 20 tags

| Rank | Tag | Tracks |
|---:|---|---:|
| 1 | electronic | 145 |
| 2 | instrumental | 140 |
| 3 | experimental | 98 |
| 4 | acoustic | 84 |
| 5 | electronica | 75 |
| 6 | soundtrack | 71 |
| 7 | ambient | 70 |
| 8 | folk | 66 |
| 9 | tracks to sync | 63 |
| 10 | pop | 52 |
| 11 | dub | 48 |
| 12 | rock | 44 |
| 13 | dance | 44 |
| 14 | kid-friendly | 42 |
| 15 | children | 42 |
| 16 | piano | 41 |
| 17 | horror | 41 |
| 18 | guitar | 40 |
| 19 | childrens music | 40 |
| 20 | hip hop | 38 |

## Echonest coverage

| Metric | Value |
|---|---:|
| Small tracks present in `echonest.csv` | 1,294 / 8,000 (16.18%) |

## Broken / short files

| Track ID | Split | Genre | Known audio length | Result in `librosa.load` |
|---|---|---:|---:|---|
| 098565 | training | Hip-Hop | 1.6 s | load failed |
| 098567 | training | Hip-Hop | 0.5 s | load failed |
| 098569 | training | Hip-Hop | 1.5 s | load failed |
| 099134 | training | Electronic | 0 s | load failed |
| 108925 | training | Rock | 0 s | load failed |
| 133297 | training | Experimental | 0 s | load failed |

## Audio format

| Track ID | Sample rate | Channels | Duration |
|---|---:|---:|---:|
| 113266 | 44,100 Hz | 2 | 29.977 s |
| 021995 | 44,100 Hz | 2 | 29.977 s |
| 004096 | 44,100 Hz | 2 | 29.977 s |
| 123485 | 44,100 Hz | 2 | 29.977 s |
| 054467 | 44,100 Hz | 2 | 29.977 s |

## Listening notes
