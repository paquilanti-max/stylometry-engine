# Three authors

Thirty excerpts of about 500 words: ten each by Jane Austen, Charles Dickens and Mark Twain, every
author from three novels. Enough to try the tools offline; far too small to rank models.

| Author | Work | Excerpts | Project Gutenberg |
|---|---|---|---|
| Austen | *Emma* | 3 | [158](https://www.gutenberg.org/ebooks/158) |
| Austen | *Pride and Prejudice* | 4 | [1342](https://www.gutenberg.org/ebooks/1342) |
| Austen | *Sense and Sensibility* | 3 | [161](https://www.gutenberg.org/ebooks/161) |
| Dickens | *A Tale of Two Cities* | 4 | [98](https://www.gutenberg.org/ebooks/98) |
| Dickens | *Great Expectations* | 3 | [1400](https://www.gutenberg.org/ebooks/1400) |
| Dickens | *Oliver Twist* | 3 | [730](https://www.gutenberg.org/ebooks/730) |
| Twain | *A Connecticut Yankee in King Arthur's Court* | 3 | [86](https://www.gutenberg.org/ebooks/86) |
| Twain | *Adventures of Huckleberry Finn* | 4 | [76](https://www.gutenberg.org/ebooks/76) |
| Twain | *The Adventures of Tom Sawyer* | 3 | [74](https://www.gutenberg.org/ebooks/74) |

The works are in the public domain (the authors died in 1817, 1870 and 1910). The excerpts are evenly
spaced through each novel and were not hand-picked, except that chunks containing a chapter heading
or a bracketed note are skipped. Quotes and dashes follow one convention, so that they do not give
away the transcriber. `data/build_sample.py` rebuilds the folder.

File names follow `<work>__<number>.txt`. `load_directory` gives all chunks of a work the same source.
Use `group_split`, which keeps a novel on one side: otherwise a model can win by recognising the
characters' names.
