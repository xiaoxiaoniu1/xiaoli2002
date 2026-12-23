# 要完成什么
# 需要实现的函数/类
# 对应测试

# Byte-Pair Encoding (BPE) Tokenizer 
##  The Unicode Standard
Unicode 是一种将字符映射为整数 码点（code points） 的文本编码标准，截至 Unicode 16.0（发布于 2024 年 9 月），该标准共定义了 154,998 个字符，覆盖 168 种书写系统（scripts）

例如，字符 "s" 的码点是 115，通常记作 U+0073，其中 U+ 是约定俗成的前缀，而 0073 是其十六进制表示，字符 "牛" 的码点是 29275

在 Python  中，你可以使用 ord() 函数将单个 Unicode 字符转换为其对应的整数码点，而 chr() 函数则可以将一个整数码点转换为对应的 Unicode 字符串
### problem1:`chr(0)` 返回的是哪个 Unicode 字符？
’\x00‘
### problem2:当该字符出现在文本中时会发生什么？
![[Pasted image 20260607173210.png]]
会把两段字符直接合并起来
## Unicode Encodings
虽然 Unicode 标准定义了从字符到码点（整数）的映射关系，但直接在 Unicode 码点上训练分词器在实际中并不可行，因为这样得到的词表会异常庞大（大约 15 万个词表项），而且非常稀疏（许多字符出现频率极低）

因此，我们通常会使用 Unicode 编码方式，将一个 Unicode 字符转换为一串字节序列。Unicode 标准本身定义了三种编码方案：UTF-8、UTF-16 和 UTF-32，其中 UTF-8 是互联网上的主流编码方式（超过 98% 的网页 使用 UTF-8）。

在 Python 中，可以使用 encode() 函数将一个 Unicode 字符串编码为 UTF-8；如果想查看 bytes 对象底层的字节值，可以对其进行迭代（例如调用 list()）。最后，可以使用 decode() 函数将 UTF-8 字节串解码回 Unicode 字符串。
```python
>>> test_string = "hello! こんにちは!"
>>> utf8_encoded = test_string.encode("utf-8")
>>> print(utf8_encoded)
b'hello! \xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf!'
>>> list(utf8_encoded)
[104, 101, 108, 108, 111, 33, 32, 227, 129, 147, ...]
>>> len(test_string)
13
>>> len(utf8_encoded)
23

```
通过将 Unicode 码点序列转换为字节序列（例如使用 UTF-8 编码），我们实际上是把一个由 0 到 154,997 范围内整数（码点）组成的序列，映射为一个由 0 到 255 范围内整数（字节值）组成的序列，长度为 256 的字节级词表在实际处理中要更易于管理。

**UTF-8 不是把一个码点整数直接压成一个字节**，而是把一个 Unicode 码点拆成若干个 **8-bit 字节**来表示。
Unicode 码点可以是很大的整数，比如：
A      -> U+0041
你     -> U+4F60
🙂     -> U+1F642
但计算机底层常用的最小文本存储单位是 **byte**，一个 byte 只有 8 位，所以它的取值范围只能是：
0～255

UTF-8的作用就是规定对每一个 Unicode 码点，使用 1 到 4 个字节来表示它。
例如：
'A'   U+0041  ->  65
'你'  U+4F60  ->  228, 189, 160
'🙂'  U+1F642 ->  240, 159, 153, 130

UTF-8的编码规则大概是：
U+0000   ~ U+007F    -> 1 个字节
U+0080   ~ U+07FF    -> 2 个字节
U+0800   ~ U+FFFF    -> 3 个字节
U+10000  ~ U+10FFFF  -> 4 个字节
![[Pasted image 20260607173303.png]]
UTF-8保证有一套规则：Unicode 码点序列 -> UTF-8 字节序列，UTF-8 字节序列 -> Unicode 码点序列
在采用 字节级分词 时，我们无需担心词表外（out-of-vocabulary, OOV）token 的问题，因为任何输入文本都可以表示为一个由 0 到 255 之间整数构成的字节序列
### problem1:为什么在 tokenizer 训练中更倾向使用 UTF-8，而不是 UTF-16 / UTF-32？
UTF-8 更适合把文本稳定、紧凑、兼容地转成 byte 序列，再在 byte 层面做 BPE / unigram / byte-level tokenizer 训练。
![[Pasted image 20260607174417.png]]
![[Pasted image 20260607174457.png]]
![[Pasted image 20260607174516.png]]
![[Pasted image 20260607174541.png]]
![[Pasted image 20260607174603.png]]
![[Pasted image 20260607174747.png]]
![[Pasted image 20260607174840.png]]
### problem2:下列 UTF-8 解码函数是错误的，为什么？请给出一个会产生错误结果的输入示例，并解释原因。
```python
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])

>>> decode_utf8_bytes_to_str_wrong("hello".encode("utf-8"))
'hello'

```
原因是 UTF-8 解码必须把整个字节序列作为整体来看，才能判断哪些字节属于同一个字符。
你现在的这个只适用于纯ASCII文本，比如‘hello’，但遇到中文、emoji、日文、韩文、特殊符号等多字节 UTF-8 字符时就会失败。
UTF-8 的基本解码单位不是单个 byte，而是一个完整的 UTF-8 字节序列。该函数破坏了多字节字符的边界。
正确写法应该是：
```python
def decode_utf8_bytes_to_str(bytestring: bytes):
    return bytestring.decode("utf-8")
```

### problem3:给出一个 **无法解码为任何 Unicode 字符的 2-byte 序列**。
![[Pasted image 20260607175548.png]]

## Subword Tokenization
虽然字节级（byte-level）分词可以缓解词级（word-level）分词器所面临的词表外（out-of-vocabulary, OOV）问题，但文本直接分解为字节会 导致输入序列极其冗长，这会拖慢模型训练速度，因为在模型的每一步计算中都需要处理更长的序列

例如，在词级语言模型中，一个包含 10 个单词的句子可能只有 10 个 token；但在字符级（character-level）模型中，这个句子可能会变成 50 个甚至更多的 token（具体取决于单词长度）。处理这些更长的序列会显著增加每一步的计算量，此外，在字节级序列上进行语言建模也更加困难，因为更长的输入序列会在数据中引入更强的长期依赖关系。

子词分词（subword tokenization）位于词级（word-level）分词和字节级（byte-level）分词之间，是二者的折中方案。需要注意的是，字节级分词器的词表大小是 256（对应字节值 0-255），子词分词器通过使用更大的词表来换取对输入字节序列更好的压缩结果。举例来说，如果字节序列 b'the' 在原始数据中频繁出现，那么在词表中为它分配一个条目，就可以将原本长度为 3 的 token 序列压缩成一个单独的 token。

那么，我们该如何选择要加入词表的这些子词单元呢？[Sennrich+ 2016] 提出 字节对编码（Byte Pair Encoding, BPE [Gage 1994]），这是一种压缩算法，它通过迭代地将出现频率最高地字节对 “合并”（merge）成一个新的、未使用过的索引。该算法不断向词表中添加子词 token，以最大化输入序列的压缩率 – 如果某个词在输入文本中出现得足够频繁，它最终就会被表示为一个单独的子词单元。

通过 BPE 构建词表的子词分词通常被称为 BPE 分词器，在本次作业中，我们将实现一个 字节级 BPE 分词器，其中词表项可以是单个字节，也可以是由多个字节合并而成的序列，这种方式在处理词表外（OOV）问题和保持输入序列长度可控之间取得了良好的平衡，构建 BPE 分词器词表的过程通常被称为对 BPE 分词器进行 “训练”

## BPE Tokenization Training
BPE 分词器的训练过程主要由于三个步骤组成
### Step 1: Vocabulary Initialization
分词器的词表是从 **字节字符串 token 到整数 ID 的一一映射**，由于我们训练的是一个字节级 BPE 分词器，初始词表就是所有可能字节的集合，因为字节共有 256 种取值，所以初始词表的大小为 256
### Step 2: Pre-tokenization
在拥有词表之后，原则上你可以统计文本中哪些字节经常相邻出现，并从出现频率最高的字节对开始进行合并，然而，这样做的计算开销非常大，因为每一次合并都需要对整个语料 进行一次完整遍历。此外，直接在整个语料上合并字节，可能会生成一些仅在标点符号上有所差异的 token（例如 dog! 和 dog.），尽管它们在语义上高度相似（仅标点符号不同），但却会被分配为完全不同的 token ID

为了解决这个问题，我们会先对语料进行 pre-tokenize（预分词），你可以将预分词理解为一种粗粒度的分词方式，它有助于统计字符对的共现频率。举例来说，单词 "text" 在语料中可能出现了 10 次，在这种情况下，当我们统计字符 't' 和 'e' 的相邻出现频率时，就可以直接将计数增加 10，而不需要逐字节地扫描整个语料。由于我们训练的是字节级 BPE 模型，每个预分词都会被表示为一段 UTF-8 字节序列
[[Sennrich+ 2016]](https://arxiv.org/abs/1508.07909) 提出的原始 BPE 实现中，预分词方式只是简单地按空白字符进行分割即 `s.split(" ")`，相比之下，我们将使用一种 **基于正则表达式的预分词器**（GPT-2 所采用的方法，[[Radford+ 2019]](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)）

```python
>>> PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+|?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

```
为了更直观地理解这个预分词的行为，可以通过交互方式对一些文本进行分割，例如：
```python
>>> # requires `regex` package
>>> import regex as re
>>> re.findall(PAT, "some text that i'll pre-tokenize")
['some', ' text', ' that', ' i', "'ll", ' pre', '-', 'tokenize']

```
在代码实现中，你应当使用 `re.finditer`，以避免在构建预分词到频次统计映射时，将所有预分词结果一次性存储在内存中
### Step 3: Compute BPE merges
在将输入文本转换为预分词，并将每个预分词表示为 UTF-8 字节序列之后，我们就可以计算 BPE 合并操作，也就是训练 BPE 分词器

从整体流程上看，BPE 算法会迭代地统计所有字节对的出现频率，并找出频率最高的一对，例如 ("A", "B")，该最高频字节对的每一次出现都会在合并步骤中被替换为一个新的 token "AB"，这个新生成的 token 会被加入到词表中，因此，BPE 训练完成后的最终词表大小等于初始词表大小（本例中为 256）加上训练过程中执行的 BPE 合并次数

为了提高 BPE 训练过程的效率，我们不会考虑跨越预分词边界的字节对

Note：原始的 BPE 定义 [Sennrich+ 2016] 中包含了词尾标记（end-of-word token），在字节级 BPE 模型中我们不再显式加入词尾标记，因为所有字节（包括空格和标点符号）本身就已经包含在模型词表中，由于我们显式表示了空格和标点，学习到的 BPE 规则自然会反映出词边界信息

当存在多个字节对具有相同的最高频率时，我们会通过词典序（lexicographically）比较来打破并列情况，选择 词典序更大的字节对 进行合并。例如，如果字节对 ("A", "B")、("A", "C")、("B", "ZZ") 以及 ("BA", "A") 都具有最高频率，那么我们会选择合并 ("BA", "A")

Special tokens（特殊 token）

在实际应用中，常常会使用某些特殊字符串（例如 <|endoftext|>）来编码元信息（如文档之间的边界），在对文本进行编码时，通常希望将这些字符串视为特殊 token，它们不应被拆分成多个 token，而是始终作为一个整体保留下来。例如，序列结束标记 <|endoftext|> 必须始终作为一个单独的 token（即一个整数 ID），这样我们才能明确知道模型何时应当停止生成文本。因此，这些 token 必须显式地加入词表，并且它们拥有 固定且唯一的 token ID

[Sennrich+ 2016] 在其论文中的 Algorithm 1 给出了一个 BPE 分词器训练的实现，本质上遵循了我们前面介绍的推理步骤，但该实现并不高效，作为一个练习，实现并测试该函数有助于加深你对 BPE 分词器训练流程的理解

#### BPE 扩大的不是 UTF-8 的“字节取值范围”，而是 tokenizer 的“词表项数量”。
UTF-8的字节值永远只有0～255，这个不会变，BPE不会创造新的字节值，但是tokenizer的词表不是只存“单个字节”，而是可以存
```text
单个字节
多个字节组成的序列
多个字符组成的片段
常见单词
常见子词
常见空格+单词组合
```

所以词表会扩大，比如一开始 byte-level tokenizer 的基础词表是 256 个：
token id 0    -> byte 0
token id 1    -> byte 1
...
token id 255  -> byte 255
这个时候每个token只代表一个UTF-8字节，假设有中文字符“你”，它的UTF-8字节序列是：E4 BD A0，也就是十进制228 189 160
如果没有BPE，分次结果就是[228, 189, 160]三个token，BPE会看训练语料。假设它发现：
```
228 189
```

经常一起出现，于是合并，新增一个 token：

```
token id 256 -> bytes [228, 189]
```

词表从 256 个变成 257 个。

然后它又发现：

```
[228, 189] 160
```

也经常一起出现，于是继续合并：

```
token id 257 -> bytes [228, 189, 160]
```

这时候：
```
你
```

就可以直接表示成：

```
[257]
```

而不是：

```
[228, 189, 160]
```

注意：**257 不是一个 UTF-8 字节值。**

它只是 tokenizer 词表里的一个编号，表示：

```
E4 BD A0
```

这一整段字节序列。
GPT-2 的 byte-level BPE 大概就是这个思想：

```
初始词表：256 个 byte token然后不断合并高频 byte/token pair每合并一次，新增一个 token最终得到几万个 token
```

所以 GPT-2 的词表不是 256，而是大约 5 万。

它不是因为 UTF-8 有 5 万个字节值，而是因为 BPE 学到了很多高频字节序列，例如：

```
" the""ing""tion""hello""你""中国""人工智能"
```

这些都可以作为新的 token 出现在词表里。

## Experimenting with BPE Tokenizer Training

我们将在 TinyStories 数据集上训练一个 字节级 BPE 分词器，有关如何查找和下载该数据集的说明可以在第 1 小节中找到，在开始之前，我们建议你先浏览一下 TinyStories 数据集，以对其中的内容有一个整体认识

Parallelizing pre-tokenization（并行化预分词）

你会发现，预分词步骤是整个流程中的一个主要性能瓶颈，你可以通过 Python 内置的 multiprocessing 库对代码进行并行化，从而加速预分词过程。

具体来说，我们建议在并行实现预分词时，对语料进行 分块（chunking），并确保每个块的边界都处于一个特殊 token 的起始位置，你可以使用下面链接中提供的起始代码（保持原样使用）来获取这些边界，然后将工作分配到不同的线程中：

https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_basics/pretokenization_example.py

这种分块方式始终是安全的，因为我们 绝不会再文档边界之间进行合并，在本次作业中，你可以始终采用这种切分策略，不必担心语料中不存在 <|endoftext|> 这一极端情况

Removing special tokens before pre-tokenization（在预分词前移除特殊 token）

在使用正则模式进行预分词（例如使用 re.finditer）之前，你应当从语料（或在并行实现中，从每个语料块）中 移除所有特殊 token，同时，要确保你是 按特殊 token 本身进行切分的，这样就不会在文本分隔符的两侧发生合并

例如，如果你的语料（或语料块）是：
```text
[Doc1]\<|endoftext|>[Doc2]
```
你应当先按特殊 token \<|endoftext|> 进行切分，并分别对 [Doc 1] 和 [Doc 2] 进行预分词，从而保证不会在文档边界之间发生合并

这一过程可以通过 re.split 来完成，并使用 "|".join(special_tokens) 作为分隔符，需要注意对正则中的 | 字符进行正确转义，因为该字符本身也可能出现在特殊 token 中，测试用例 test_train_bpe_special_tokens 会对此进行验证

Optimizing the merging step（优化合并步骤）

在前面的示例中，BPE 训练的朴素实现速度较慢，这是因为每一次合并操作都需要遍历所有字节对，以找出出现频率最高的那一对

然而，在一次合并之后，真正发生变化的计数只包括那些 与被合并字节对发生重叠的字节对，因此，可以通过为所有字节对建立索引，并在合并后对相关计数进行 增量更新，而不是每次都显式地重新统计所有字节对，从而显著提升 BPE 训练速度

通过这种缓存与增量更新的策略，可以获得明显的性能提升，不过需要注意的是，在 Python 中，BPE 训练中的合并步骤本身是无法并行化的

**Low-Resource/Downscaling Tip: Profiling**

应当使用诸如 **cProfile** 或 **scalene** 等性能分析工具来识别在实现过程中存在的性能瓶颈，并将优化工作重点放在这些瓶颈上

**Low-Resource/Downscaling Tip: “Downscaling”**

与其一开始就在完整的 TinyStories 数据集上训练分词器，我们更推荐你先在数据的一个小子集上进行训练，即所谓的 “调试数据集（debug dataset）”

例如，你可以先在 TinyStories 的验证集上训练分词器，该数据集的规模约为 22K 文档，而不是完整数据集的 212 万文档。这体现了一种通用的开发策略：在条件允许的情况下，通过下采样来加速开发流程，例如使用更小的数据集、更小的模型规模等

在选择调试数据集或超参数配置的规模时，需要仔细权衡：一方面，调试数据集应当足够大，以便暴露与完整配置相同的性能瓶颈（这样你所做的优化才能在完整训练中同样生效）；另一方面，它又不能大到导致运行时间过长，从而影响开发效率

## BPE Tokenizer:Encoding and Decoding

在作业的前一部分中，我们已经实现了一个函数，用于在输入文本上训练 BPE 分词器，从而得到分词器的词表以及一系列 BPE 合并规则，现在，我们将实现一个 BPE 分词器，它可以 **加载已有的词表和合并规则**，并利用这些信息在文本与 token ID 之间进行编码与解码。

### Encoding text
使用 BPE 对文本进行编码的过程与训练 BPE 词表的流程高度相似，主要包括以下几个步骤：

#### Step1:Pre-tokenize

首先对输入序列进行预分词，并将每个预分词表示为一段 UTF-8 字节序列，就像在 BPE 训练阶段所做的那样。随后，我们会在每个预分词内部，将这些字节合并成词表中的 token，每个预分词都是 **独立处理的**，不会跨越预分词边界进行合并。

#### Step2:Apply the merges

接着，我们按照 **BPE 训练时合并规则的生成顺序**，将得到的词表元素合并序列依次应用到预分词上

**Example (bpe_encoding): BPE encoding example**

例如，假设输入字符串为 "the cat ate"，词表为：
```text
{0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't', 6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b'at'}
```

并且已经学习到的合并规则为：
```text
[(b't', b'h'), (b' ', b'c'), (b' ', b'a'), (b'th', b'e'), (b'a', b't')]
```

首先，预分词器会将输入字符串拆分为：

['the', 'cat', 'ate']

接下来，我们依次处理每一个预分词，并按照 BPE 合并规则对其进行编码

第一个预分词 "the"，最初被表示为字节序列 [b't', b'h', b'e']，查看合并规则列表后，我们发现第一个可应用的合并规则是 (b't', b'h')，于是将其合并，得到 [b'th', b'e']，然后再次从合并规则列表中查找下一个可应用的规则，发现 (b'th', b'e') 可用，于是进一步合并为 [b'the']。此时，再回顾合并规则列表，已经没有可以继续应用的规则（因为整个预分词已经合并成了单个 token），因此合并过程结束，对应的 token ID 为 [9]

第二个预分词 "cat"，在应用 BPE 合并规则后，被表示为 [b'c', b'a', b't']，对应的 token ID 序列为 [7, 1, 5]。第三个预分词 "ate"，在应用 BPE 合并规则后，被表示为 [b'at', b'e']，对应的 token ID 序列为 [10, 3]

因此，输入字符串 "the cat ate" 的最终编码结果为 [9, 7, 1, 5, 10, 3]

**Special tokens（特殊 token）**

在对文本进行编码时，你的分词器应当能够正确处理 用户自定义的特殊 token，这些 token 会在构建分词器时提供

**Memory considerations（内存方面的考虑）**

假设我们需要对一个无法整体载入内存的大型文件进行分词，为了高效地处理这样的文件（或其他数据流），我们需要将其拆分为 可管理的小块（chunks），并逐块进行处理，从而使内存使用量保持与文本规模线性相关的常数级

在这种分块处理的过程中，必须确保 token 不会跨越块边界，否则，得到的分词结果将与一次性将完整序列载入内存并进行分词的朴素做法不同，从而产生不一致的结果

### Decoding text

要将一串整数形式的 token ID 解码回原始文本，我们可以直接在词表中查找每个 ID 对应的条目（即一段字节序列），将这些字节序列拼接起来，然后再将拼接后的字节解码为一个 Unicode 字符串

需要注意的是，输入的 token ID 并不一定保证能够解码为合法的 Unicode 字符串，因为用户可能传入任意的整数 ID 序列。如果在解码过程中得到的字节序列无法形成合法的 Unicode 字符串，你应当将这些格式错误的字节替换为官方的 Unicode 替换字符 U+FFFD

bytes.decode 的 errors 参数控制 Unicode 解码错误的方式，使用 errors="replaces" 时，所有格式错误的数据都会被自动替换为该替换字符

Note：关于 Unicode 替换字符的更多信息，可参考 en.wikipedia.org/wiki/Specials_(Unicode_block)#Replacement_character

token ID → bytes → concatenate → UTF-8 decode
若非法 UTF-8：
使用 Unicode replacement character U+FFFD
bytes.decode(errors="replace")


# Byte-pair Encoding(BPE) Tokenizer Implement
## Problem(train_bpe):BPE tokenizer Training

Deliverable：请编写一个函数：给定一个输入文本文件的路径，用于训练一个 字节级 BPE 分词器 ，你的 BPE 训练函数至少需要支持以下输入参数:


- input_path: str：指向包含 BPE 分词器训练数据的文本文件路径
- vocab_size: int：一个正整数，用于指定最终词表的最大大小，包括初始字节词表、合并过程中生成的词表项以及所有特殊 token
- special_tokens: list[str]：需要加入词表的字符串列表，这些特殊 token 不会以其他方式影响 BPE 的训练过程
你的BPE训练函数应当返回训练得到的词表和合并规则：


- vocab: dict[int, bytes]：分词器的词表，一个从 int词表中的 token ID）到 bytes（token 对应的字节序列）的映射

- merges: list[tuple[bytes, bytes]]：训练过程中产生的 BPE 合并列表，列表中的每一项是一个由 bytes 组成的二元组 (\<token1>, \<token2>)，表示 \<token1> 与 \<token2> 被合并，合并规则应当按照 创建顺序 排列

为了使用我们提供的测试用例来验证你的 BPE 训练函数，你需要先实现测试适配器 [adapters.run_train_bpe]，然后运行：

```python
uv run pytest tests/test_train_bpe.py

```

bpe训练代码
```python
import os
import regex as re
  

# GPT-2-style regex pre-tokenizer (requires third-party `regex`)

GPT2_PRETOKENIZE_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

GPT2_REGEX = None

  

def get_gpt2_regex():
    #re.compile()的作用是：把一个正则表达式字符串，提前编译成一个“正则对象”，以后就可以用这个对象反复做匹配、查找、替换。，也就是可以优化，多次使用时方便
    #GPT2_PRETOKENIZE_PATTERN只是一个正则表达式字符串，GPT2_REGEX才是一个正则对象，可以用来进行匹配、查找、替换等操作。
    global GPT2_REGEX
    
    if GPT2_REGEX is None:

        GPT2_REGEX=re.compile(GPT2_PRETOKENIZE_PATTERN)

    return GPT2_REGEX

  

def train_bpe(
input_path:str | os.PathLike,#input_path既可以接收字符串类型的路径，也可以接收os.PathLike类型的路径（如Path对象），这使得函数更加灵活，可以处理不同类型的路径输入。
vocab_size:int,
special_tokens:list[str],
**kwargs
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    if vocab_size <=0:
        raise ValueError('vocab_size must be a positive integer')

    if vocab_size <= 256+len(special_tokens):
        raise ValueError('vocab_size must be greater than 256 + len(special_tokens)')

    # ---- vocab init: 256 single-byte tokens + special tokens ----

    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    next_id = 256

    for token in special_tokens:
        vocab[next_id] = token.encode("utf-8")
        next_id += 1


    # ---- pre-tokenization + counting (special tokens are hard boundaries) ----

    rx = get_gpt2_regex()
    word_freq: dict[tuple[bytes, ...], int] = {}

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
        if not text:
            return vocab, []

    # split by each special token; drop the special tokens from training stats
    spans = [text]
    
    for s_tok in special_tokens:
        new_spans: list[str] = []
        for sp in spans:
            if sp:
                new_spans.extend(sp.split(s_tok))
        spans = new_spans
        
    for sp in spans:
        if not sp:
            continue
        for m in rx.finditer(sp):
            piece = m.group(0)
            if not piece:
                continue
            bts = piece.encode("utf-8")
            key = tuple(bytes([b]) for b in bts)
            word_freq[key] = word_freq.get(key, 0) + 1

    # ---- BPE merges ----

    merges: list[tuple[bytes, bytes]] = []
    while next_id < vocab_size:
        # count pair frequenices
        pair_counts: dict[tuple[bytes, bytes], int] = {}
        for word, freq in word_freq.items():
            if len(word) < 2:
                continue
            prev = word[0]
            for cur in word[1:]:
                pair = (prev, cur)
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                prev = cur

        if not pair_counts:
            break

        # choose most frequent; tie-break by lexicographically largest pair
        (a, b), best_count = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
        
        if best_count <= 0:
            break

        new_token = a + b
        merges.append((a, b))
        vocab[next_id] = new_token
        next_id += 1

        # replace occurrences of (a,b) in every word
        new_word_freq: dict[tuple[bytes, ...], int] = {}
        for word, freq in word_freq.items():
            if len(word) < 2:
                new_word_freq[word] = new_word_freq.get(word, 0) + freq
                continue

            merged: list[bytes] = []
            i = 0
            L = len(word)
            while i < L:
                if i < L - 1 and word[i] == a and word[i + 1] == b:
                    merged.append(new_token)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1

            key = tuple(merged)
            new_word_freq[key] = new_word_freq.get(key, 0) + freq

        word_freq = new_word_freq

    return vocab, merges
```
### Step1:vocab init
```python
vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
next_id = 256
for token in special_tokens:
    vocab[next_id] = token.encode("utf-8")
    next_id += 1

```
`vocab` 词表是一个字典类型的变量，其 key 表示 token id（整数），其 value 表示这个 token 对应的 **字节序列**，这个字典中最先存储的是 base vocabulary 也就是所有可能的单字节
`next_id` 代表当前新 token 应该分配的下一个 id，由于初始的 0~255 被用掉了，所以从 256 开始往后加，先加函数传参进来的 special tokens，然后再加 merge 产生新的 token
### Step2:pre-tokenization+counting

```python
 # ---- pre-tokenization + counting (special tokens are hard boundaries) ----

    rx = get_gpt2_regex()
    word_freq: dict[tuple[bytes, ...], int] = {}

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
        if not text:
            return vocab, []

    # split by each special token; drop the special tokens from training stats
    spans = [text]
    
    for s_tok in special_tokens:
        new_spans: list[str] = []
        for sp in spans:
            if sp:
                new_spans.extend(sp.split(s_tok))
        spans = new_spans
        
    for sp in spans:
        if not sp:
            continue
        for m in rx.finditer(sp):
            piece = m.group(0)
            if not piece:
                continue
            bts = piece.encode("utf-8")
            key = tuple(bytes([b]) for b in bts)
            word_freq[key] = word_freq.get(key, 0) + 1
```

这部分代码读取训练文本，移除特殊 token，然后使用 GPT-2 正则进行预分词；最后把每个预分词片段转换成单字节 token 序列，并统计每种序列出现了多少次。
最终得到的word_freq类似：
```python
{
    (b"h", b"e", b"l", b"l", b"o"): 3,
    (b" ", b"w", b"o", b"r", b"l", b"d"): 2,
    (b"\xe4", b"\xbd", b"\xa0"): 5,
}
```
这是后续BPE统计相邻token pair频率的基础
#### 初始正则表达式和频率表

```python
rx = get_gpt2_regex()
word_freq: dict[tuple[bytes, ...], int] = {}
```
这是一个字典：

```
键：一个预分词片段对应的单字节 token 序列值：这个片段在语料中出现的次数
```

例如 `"hello"` 对应：

```
(b"h", b"e", b"l", b"l", b"o")
```

如果 `"hello"` 出现了 4 次：

```
{(b"h", b"e", b"l", b"l", b"o"): 4}
```

之所以使用 `tuple`，是因为：

- `tuple` 不可变，可以作为字典的键；
- `list` 可变，不能作为字典的键。

下面这样不行：

```
word_freq[[b"h", b"i"]] = 1
```

会报：

```
TypeError: unhashable type: 'list'
```

而下面可以：

```
word_freq[(b"h", b"i")] = 1
```

#### 读取整个训练文件

```python
with open(input_path, "r", encoding="utf-8") as f:
    text = f.read()
```
这里用 UTF-8 方式打开文件，并一次性读入全部文本。

假设文件内容是：

```
hello world
hello 你好
```

那么：

```
text == "hello world\nhello 你好"
```

这里的 `text` 类型是：

```
str
```

此时还没有转换为字节。

#### 处理空文件
```
if not text:    return vocab, []
```

如果文件为空：

```
text == ""
```

就直接返回：

```
vocab, []
```

其中：

- `vocab` 是已经建立的基础词表和特殊 token；
- `[]` 表示没有学习到任何 BPE merge。

这可以避免后续代码对空数据进行无意义处理。

#### 将特殊token从训练统计中删除

```python
spans = [text]
for s_tok in special_tokens:
    new_spans: list[str] = []
    for sp in spans:
        if sp:
            new_spans.extend(sp.split(s_tok))
    spans = new_spans
```
这部分需要重点理解。

特殊 token 已经被人为加入词表，因此通常不希望 BPE 把它当作普通文本参与合并统计。

例如：

```
special_tokens = ["<|endoftext|>"]
```

训练文本是：

```
hello<|endoftext|>world
```

我们希望普通训练文本是：

```
helloworld
```

而不希望正则和 BPE 处理：

```
<|endoftext|>
```

**第一步**
```
spans = [text]
```

最开始把全文放进列表。

例如：

```
spans = [    "hello<|endoftext|>world"]
```

为什么使用列表，而不是直接处理一个字符串？

因为一个特殊 token 可能把文本切成很多段，而且后面还可能继续按照其他特殊 token 切分。

**第二步：遍历所有特殊token**

这里的特殊token是提前给出的

```
for s_tok in special_tokens:
```

假设：

```
special_tokens = [    "<eos>",    "<pad>",]
```

代码会先按照 `<eos>` 切分，再按照 `<pad>` 切分。

**第三步：准备存储切分结果**

```
new_spans: list[str] = []
```

用于存储当前特殊 token 切分出的普通文本片段。

**第四步：对已有文本片段逐个切分**

```python
for sp in spans:    
	if sp: 
       new_spans.extend(sp.split(s_tok))
```

例如：

```
sp = "hello<eos>world"
s_tok = "<eos>"
```

执行：

```python
sp.split(s_tok)
```

得到：

```
["hello", "world"]
```

注意：`split()` 返回列表。

使用：

```python
new_spans.extend(["hello", "world"])
```

结果是：

```python
new_spans == ["hello", "world"]
```

如果使用 `append`：

```python
new_spans.append(sp.split(s_tok))
```

结果会变成嵌套列表：

```python
[["hello", "world"]]
```

因此这里必须使用 `extend`。

#### 遍历所有普通文本片段

```python
for sp in spans:    
	if not sp:        
		continue
```

逐个处理删除特殊 token 后剩余的文本。

例如：

```
spans = [    "hello",    "",    "world",]
```

空字符串没有内容，直接跳过：

```python
if not sp:    
	continue
```

为什么可能产生空字符串？

例如：

```
"<eos>hello".split("<eos>")
```

结果是：

```
["", "hello"]
```

再例如：

```
"hello<eos>".split("<eos>")
```

得到：

```
["hello", ""]
```

#### 使用GPT-2正则进行预分词

```python
for m in rx.finditer(sp):    
	piece = m.group(0)
```

 **rx.finditer(sp)**

`finditer()` 会依次寻找所有匹配项，并返回匹配对象。

例如：

```
sp = "Hello world! 123"
```

GPT-2 正则可能匹配出：

```
"Hello"" world""!"" 123"
```

`m` 不是字符串，而是一个匹配对象。

---

**m.group(0)**

```
piece = m.group(0)
```

取出当前正则匹配到的完整字符串。

例如当前匹配对象表示：

```
" world"
```

那么：

```
piece == " world"
```

其中 `group(0)` 表示完整匹配结果。

**忽略空匹配**

```python
if not piece:    
	continue
```

正常情况下，这个 GPT-2 正则一般不会产生空匹配，但这里是一层防御性判断。

#### 把预分词片段转换成UTF-8字节

```
bts = piece.encode("utf-8")
```

例如：

```
piece = "hello"
```

得到：

```
bts = b"hello"
```

它包含的字节值为：

```
68 65 6C 6C 6F
```

如果：

```
piece = "你"
```

那么：

```
bts = b"\xe4\xbd\xa0"
```

对应：

```
E4 BD A0
```

这里的 `bts` 是一个 `bytes` 对象。

#### 将这个bytes拆成单字节token
```python
key = tuple(bytes([b]) for b in bts)
```

这是整段代码最关键的一行之一。

假设：

```
bts = b"hi"
```

遍历 `bytes` 对象时，得到的是整数：

```python
for b in bts:    
	print(b)
```

输出：

```
104 105
```

不是：

```
b"h"b"i"
```

因此需要：

```
bytes([b])
```

把整数重新包装成单字节 `bytes` 对象。

**英文示例**

```
piece = "hi"
bts = piece.encode("utf-8")
```

得到：

```
bts == b"hi"
```

执行：

```
tuple(bytes([b]) for b in bts)
```

相当于：

```
(    bytes([104]),    bytes([105]),)
```

结果：

```
key == (b"h", b"i")
```

#### 统计每个预分词片段的频率
```python
word_freq[key] = word_freq.get(key, 0) + 1
```

这行代码相当于：

```python
if key in word_freq:    
	word_freq[key] += 1
else:    
	word_freq[key] = 1
```

**word_freq.get(key, 0)**

表示：

- 如果 `key` 已经存在，获取原来的出现次数；
- 如果不存在，返回默认值 `0`。

然后加 `1`。

---

**示例**

第一次遇到 `"hello"`：

```
key = (b"h", b"e", b"l", b"l", b"o")
```

此时字典里没有它：

```
word_freq.get(key, 0)# 0
```

所以：

```
word_freq[key] = 0 + 1
```

得到：

```
{    (b"h", b"e", b"l", b"l", b"o"): 1}
```

第二次遇到 `"hello"`：

```
word_freq.get(key, 0)# 1
```

更新为：

```
{    (b"h", b"e", b"l", b"l", b"o"): 2}
```

### Step3:BPE merges

```python
 # ---- BPE merges ----

    merges: list[tuple[bytes, bytes]] = []
    while next_id < vocab_size:
        # count pair frequenices
        pair_counts: dict[tuple[bytes, bytes], int] = {}
        for word, freq in word_freq.items():
            if len(word) < 2:
                continue
            prev = word[0]
            for cur in word[1:]:
                pair = (prev, cur)
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                prev = cur

        if not pair_counts:
            break

        # choose most frequent; tie-break by lexicographically largest pair
        (a, b), best_count = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
        
        if best_count <= 0:
            break

        new_token = a + b
        merges.append((a, b))
        vocab[next_id] = new_token
        next_id += 1

        # replace occurrences of (a,b) in every word
        new_word_freq: dict[tuple[bytes, ...], int] = {}
        for word, freq in word_freq.items():
            if len(word) < 2:
                new_word_freq[word] = new_word_freq.get(word, 0) + freq
                continue

            merged: list[bytes] = []
            i = 0
            L = len(word)
            while i < L:
                if i < L - 1 and word[i] == a and word[i + 1] == b:
                    merged.append(new_token)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1

            key = tuple(merged)
            new_word_freq[key] = new_word_freq.get(key, 0) + freq

        word_freq = new_word_freq
```

```python
merges: list[tuple[bytes, bytes]] = []
```

初始化 merges 列表，`merges` 是一个列表对象，其作用是用来记录每一步合并规则 `(a, b)`，后续 tokenizer encode 会按这个顺序应用 merge

```python
while next_id < vocab_size:
```

定义外层 while 训练循环的终止条件，只要还有空位能往 vocab 里加新 token 就继续训练

```python
pair_counts: dict[tuple[bytes, bytes], int] = {}
for word, freq in word_freq.items():
    if len(word) < 2:
        continue
    prev = word[0]
    for cur in word[1:]:
        pair = (prev, cur)
        pair_counts[pair] = pair_counts.get(pair, 0) + freq
        prev = cur

```

一轮 for 循环，统计所有 “相邻 token 对” 的频次即 pair_counts

word 是一个 token 序列，它来自预分词阶段的 piece（或经过若干轮 merge 后的更新版本），例如 (b' ', b'h', b'e', b'l', b'l', b'o')，而 freq 表示的则是这个 token 序列在语料中出现了多少次，例如 " hello" 出现 50 次，那么它内部每个相邻 pair 都贡献 50 次

`pair_counts[(x, y)]` 表示 token 对 `(x, y)` 在整个训练语料中出现的总次数，例如，如果 `(b'h', b'e')` 在很多序列里出现，共计加权出现 1000 次，那么 `pair_counts[(b'h', b'e')] = 1000`

```python
if not pair_counts:
    break

(a, b), best_count = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
if best_count <= 0:
    break

```

如果没有相邻对可合并，训练到此结束，直接 break 即可

通过 max 函数优先选频次最高的 pair，如果频次一样，则比较 pair 本身（即 kv[0]），kv[0] 是 (bytes, bytes)，python 会按字典序比较，从而实现我们想要的频次相同就选字典序更大的 pair

```python
new_token = a + b
merges.append((a, b))
vocab[next_id] = new_token
next_id += 1
```

统计完最高频次的 pair 对之后我们就可以来创建新的 token 了，把它写入到 vocab 中，并记录下 merges

```python
# replace occurrences of (a,b) in every word
new_word_freq: dict[tuple[bytes, ...], int] = {}
for word, freq in word_freq.items():
    if len(word) < 2:
        new_word_freq[word] = new_word_freq.get(word, 0) + freq
        continue
    
    merged: list[bytes] = []
    i = 0
    L = len(word)
    while i < L:
        if i < L - 1 and word[i] == a and word[i + 1] == b:
            merged.append(new_token)
            i += 2
        else:
            merged.append(word[i])
            i += 1
    
    key = tuple(merged)
    new_word_freq[key] = new_word_freq.get(key, 0) + freq

word_freq = new_word_freq

```

添加完新 token 之后，我们还需要把所有 word 里面的 (a, b) 替换成 new_token，得到新的 word_freq。这是因为我们已经决定 (a, b) 现在视为一个新 token，下一轮统计 pair 时必须基于新 token 序列，否则我们会重复合并相同的局部结构，训练不会推进

首先我们会定义一个新的 new_word_freq，接着会遍历旧的 word_freq，如果长度小于 2 的序列（不可能包含 pair 相邻对）直接原样搬运过去

对于长度大于 2 的序列，则开始做 while 扫描：如果当前位置 word[i] 和 word[i+1] 恰好是 (a,b) 则把这两个 token 合成一个 new_token，指针跳过两个位置；否则当前 token 不变，直接放入 merged，指针前进一位

随后把 merged 转回 tuple 作为字典，并累计频次

我们举个具体例子走一遍就清楚了，假设这一轮我们选到了 a = b'h' 以及 b = b'e' 作为我们的 new_token（b'he'） ，并且旧的 word_freq 里有一条 token 序列为：
```python
word = (b'h', b'e', b'l', b'l', b'o')
freq = 3

```

那么经过 while 扫描之后最终我们得到：

```python
merged = [b'he', b'l', b'l', b'o'] 
key = (b'he', b'l', b'l', b'o') 
new_word_freq[key] += 3
```

在下一轮训练里，`"hello"` 这个片段不再是 `h e l l o`，而是 `he l l o`

最后，我们返回得到的词表 `vocab` 和合并规则 `merges` 即可：

```python 
return vocab,merges
```

至此完整实现了BPE Tokenizer的训练并通过了相关测试

## 优化（Parallelizing pre-tokenization）

在作业要求的 2.5 小节中提到 **Parallelizing pre-tokenization**（并行化预分词）的优化策略：预分词步骤是整个流程中的一个主要性能瓶颈，我们可以通过 Python 内置的 `multiprocessing` 库对代码进行并行化，从而加速预分词过程。

代码实现如下：

```python
import os
from collections import Counter
from multiprocessing import Pool
from cs336_basics.pretokenization_example import find_chunk_boundaries

# GPT-2-style regex pre-tokenizer (requires third-party `regex`)
GPT2_PRETOKENIZE_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# Each worker process compiles to its own regex instance
RX = None

def init_worker():
    global RX
    import regex as re
    RX = re.compile(GPT2_PRETOKENIZE_PATTERN)

def count_word_freq_from_text(text: str, special_tokens: list[str]) -> dict[tuple[bytes, ...], int]:
    """
    Perform pre-tokenization on a text chunk:
      1) Split on special tokens (special tokens do not participate in training stats)
      2) Apply GPT-2 regex pre-tokenization
      3) Encode each piece to UTF-8 bytes and split into single-byte tokens
      4) Count token-sequence frequencies
    """
    if not text:
        return {}

    # split by each special token; drop the special tokens from training stats
    spans = [text]
    for s_tok in special_tokens:
        new_spans: list[str] = []
        for sp in spans:
            if sp:
                new_spans.extend(sp.split(s_tok))
        spans = new_spans
    
    word_freq: dict[tuple[bytes, ...], int] = {}
    for sp in spans:
        if not sp:
            continue
        for m in RX.finditer(sp):
            piece = m.group(0)
            if not piece:
                continue
            bts = piece.encode("utf-8")
            key = tuple(bytes([b]) for b in bts)
            word_freq[key] = word_freq.get(key, 0) + 1
    return word_freq

def process_chunk(args) -> dict[tuple[bytes, ...], int]:
    """
    Worker entry point for processing a single file chunk.
    """
    input_path, start, end, special_tokens = args
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start)

    # Decode with errors ignored to avoid UTF-8 boundary issues
    text = chunk.decode("utf-8", errors="ignore")
    return count_word_freq_from_text(text, special_tokens)

def build_word_freq_serial(input_path : str | os.PathLike, special_tokens: list[str]) -> dict[tuple[bytes, ...], int]:
    init_worker()
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    return count_word_freq_from_text(text, special_tokens)

def build_word_freq_parallel(
    input_path: str | os.PathLike,
    special_tokens: list[str],
    num_processes: int
) -> dict[tuple[bytes, ...], int]:
    """
    Build word frequency statistics using multiprocessing.
    Chunk boundaries are aligned to special-token boundaries.    
    """
    if num_processes <= 1 or not special_tokens:
        return build_word_freq_serial(input_path, special_tokens)
    
    split_special_token = special_tokens[0].encode("utf-8")  # e.g. b"<|endoftext|>"
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, split_special_token)
    
    tasks = [(str(input_path), s, e, special_tokens) for s, e in zip(boundaries[:-1], boundaries[1:])]

    merged = Counter()
    with Pool(processes=num_processes, initializer=init_worker) as pool:
        # 
        for partial in pool.imap_unordered(process_chunk, tasks, chunksize=1):
            merged.update(partial)
    
    return dict(merged)

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    *,
    num_processes: int | None = None
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Train a byte-level BPE tokenizer.

    Returns:
        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]    
    """
    if vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")
    if vocab_size < 256 + len(special_tokens):
        raise ValueError("vocab_size too small: must be >= 256 + len(special_tokens)")

    # ---- vocab init: 256 single-byte tokens + special tokens ----
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    next_id = 256
    for token in special_tokens:
        vocab[next_id] = token.encode("utf-8")
        next_id += 1
    
    # ---- pre-tokenization + counting (parallelization) ----
    if num_processes is None:
        num_processes = min(8, os.cpu_count() or 1)
    
    file_size = os.path.getsize(input_path)

    # # For small files, multiprocessing overhead dominates; use serial
    if num_processes <= 1 or file_size < 1_000_000:  # ~1MB
        word_freq = build_word_freq_serial(input_path, special_tokens)
    else:
        word_freq = build_word_freq_parallel(input_path, special_tokens, num_processes)
    
    if not word_freq:
        return vocab, []

    # ---- BPE merges ----
    merges: list[tuple[bytes, bytes]] = []
    while next_id < vocab_size:
        # count pair frequenices
        pair_counts: dict[tuple[bytes, bytes], int] = {}
        for word, freq in word_freq.items():
            if len(word) < 2:
                continue
            prev = word[0]
            for cur in word[1:]:
                pair = (prev, cur)
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                prev = cur
        
        if not pair_counts:
            break
    
        # choose most frequent; tie-break by lexicographically largest pair
        (a, b), best_count = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
        if best_count <= 0:
            break
        
        new_token = a + b
        merges.append((a, b))
        vocab[next_id] = new_token
        next_id += 1

        # replace occurrences of (a,b) in every word
        new_word_freq: dict[tuple[bytes, ...], int] = {}
        for word, freq in word_freq.items():
            if len(word) < 2:
                new_word_freq[word] = new_word_freq.get(word, 0) + freq
                continue
            
            merged: list[bytes] = []
            i = 0
            L = len(word)
            while i < L:
                if i < L - 1 and word[i] == a and word[i + 1] == b:
                    merged.append(new_token)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            
            key = tuple(merged)
            new_word_freq[key] = new_word_freq.get(key, 0) + freq
        
        word_freq = new_word_freq
    
    return vocab, merges

```

相比于基础实现的串行版本，上面的并行化预分词版本的主要差别就三点：

**1. 预分词统计从 “全文串行” 变成了 “可并行的分块统计”

以前是 text = f.read() 然后在一个进程里 rx.finditer(text) 统计 word_freq；现在把语料按 <|endoftext|> 的边界用 find_chunk_boundaries 切成多个 chunk，每个 chunk 在独立 worker 里做同样的 regex 预分词与计数，最后用 Counter().update() 汇总成全局 word_freq，这就是 Parallelizing pre-tokenization

**2. regex 编译策略从 “主进程单例” 变成 “每个 worker 自己 compile”

旧版用 get_gpt2_regex() 在主进程 compile 一个 GPT2_REGEX；新版为了 multiprocessing 安全与性能，用 Pool(initializer=init_worker) 让每个子进程在启动时各自 compile 一份 RX，避免把 regex 对象在进程间传递/重复编译 

**3. 增加了 “小文件走串行” 的性能分支

多进程有启动和 IPC 开销，小语料反而更慢，所以我们加了当文件 size 小于大约 1M 时仍然采用串行

其余核心逻辑如 `vocab` 初始化、`pair_counts` 统计、BPE merge 基本保持不变

## 优化 (Optimizing the merging step)

在作业要求的 2.5 小节中还提到可以优化 BPE merge 步骤，通过为所有字节对建立索引，并在合并后对相关计数进行 **增量更新**，而不是每次都显式地重新统计所有字节对，从而显著提升 BPE 训练速度

代码实现如下：

```python
import os
from collections import Counter
from multiprocessing import Pool
from cs336_basics.pretokenization_example import find_chunk_boundaries

# GPT-2-style regex pre-tokenizer (requires third-party `regex`)
GPT2_PRETOKENIZE_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# Each worker process compiles to its own regex instance
RX = None

def init_worker():
    global RX
    import regex as re
    RX = re.compile(GPT2_PRETOKENIZE_PATTERN)

def count_word_freq_from_text(text: str, special_tokens: list[str]) -> dict[tuple[bytes, ...], int]:
    """
    Perform pre-tokenization on a text chunk:
      1) Split on special tokens (special tokens do not participate in training stats)
      2) Apply GPT-2 regex pre-tokenization
      3) Encode each piece to UTF-8 bytes and split into single-byte tokens
      4) Count token-sequence frequencies
    """
    if not text:
        return {}

    # split by each special token; drop the special tokens from training stats
    spans = [text]
    for s_tok in special_tokens:
        new_spans: list[str] = []
        for sp in spans:
            if sp:
                new_spans.extend(sp.split(s_tok))
        spans = new_spans
    
    word_freq: dict[tuple[bytes, ...], int] = {}
    for sp in spans:
        if not sp:
            continue
        for m in RX.finditer(sp):
            piece = m.group(0)
            if not piece:
                continue
            bts = piece.encode("utf-8")
            key = tuple(bytes([b]) for b in bts)
            word_freq[key] = word_freq.get(key, 0) + 1
    return word_freq

def process_chunk(args) -> dict[tuple[bytes, ...], int]:
    """
    Worker entry point for processing a single file chunk.
    """
    input_path, start, end, special_tokens = args
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start)

    # Decode with errors ignored to avoid UTF-8 boundary issues
    text = chunk.decode("utf-8", errors="ignore")
    return count_word_freq_from_text(text, special_tokens)

def build_word_freq_serial(input_path : str | os.PathLike, special_tokens: list[str]) -> dict[tuple[bytes, ...], int]:
    init_worker()
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    return count_word_freq_from_text(text, special_tokens)

def build_word_freq_parallel(
    input_path: str | os.PathLike,
    special_tokens: list[str],
    num_processes: int
) -> dict[tuple[bytes, ...], int]:
    """
    Build word frequency statistics using multiprocessing.
    Chunk boundaries are aligned to special-token boundaries.    
    """
    if num_processes <= 1 or not special_tokens:
        return build_word_freq_serial(input_path, special_tokens)
    
    split_special_token = special_tokens[0].encode("utf-8")  # e.g. b"<|endoftext|>"
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, split_special_token)
    
    tasks = [(str(input_path), s, e, special_tokens) for s, e in zip(boundaries[:-1], boundaries[1:])]

    merged = Counter()
    with Pool(processes=num_processes, initializer=init_worker) as pool:
        # 
        for partial in pool.imap_unordered(process_chunk, tasks, chunksize=1):
            merged.update(partial)
    
    return dict(merged)

def pairs_in_word(word: tuple[bytes, ...]) -> dict[tuple[bytes, bytes], int]:
    """
    Count adjacent pair occurrences within a single word sequence.
    """
    counts: dict[tuple[bytes, bytes], int] = {}
    if len(word) < 2:
        return counts
    prev = word[0]
    for cur in word[1:]:
        p = (prev, cur)
        counts[p] = counts.get(p, 0) + 1
        prev = cur
    return counts

def apply_merge(word: tuple[bytes, ...], a: bytes, b: bytes, new_token: bytes) -> tuple[bytes, ...]:
    """
    Replace occurrences of (a,b) with new_token.
    """
    if len(word) < 2:
        return word
    merged: list[bytes] = []
    i = 0
    L = len(word)
    while i < L:
        if i < L - 1 and word[i] == a and word[i + 1] ==b:
            merged.append(new_token)
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return tuple(merged)

def build_pair_stats(
    word_freq: dict[tuple[bytes, ...], int]
) -> tuple[dict[tuple[bytes, bytes], int], dict[tuple[bytes, bytes], set[tuple[bytes, ...]]]]:
    """
    Build:
      - pair_counts: global weighted counts for each adjacent pair
      - pair_to_words: inverted index (pair -> set of words containing that pair)
    """
    pair_counts: dict[tuple[bytes, bytes], int] = {}
    pair_to_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = {}

    for word, freq in word_freq.items():
        if len(word) < 2:
            continue
        local = pairs_in_word(word)
        for p, occ in local.items():
            pair_counts[p] = pair_counts.get(p, 0) + occ * freq
            s = pair_to_words.get(p)
            if s is None:
                pair_to_words[p] = {word}
            else:
                s.add(word)
    
    return pair_counts, pair_to_words

def remove_word_contrib(
    word: tuple[bytes, ...],
    freq: int,
    pair_counts: dict[tuple[bytes, bytes], int],
    pair_to_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]],
) -> None:
    """
    Remove a word's contribution from pair_counts and pair_to_words.
    """
    local = pairs_in_word(word)
    for p, occ in local.items():
        s = pair_to_words.get(p)
        if s is not None:
            s.discard(word)
            if not s:
                del pair_to_words[p]
        
        new_c = pair_counts.get(p, 0) - occ * freq
        if new_c <= 0:
            pair_counts.pop(p, None)
        else:
            pair_counts[p] = new_c

def add_word_contrib(
    word: tuple[bytes, ...],
    add_freq: int,
    pair_counts: dict[tuple[bytes, bytes], int],
    pair_to_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]],
    *,
    word_is_new: bool,
) -> None:
    """
    Add a word's contribution to pair_counts and pair_to_words.
    """
    if len(word) < 2:
        return
    local = pairs_in_word(word)
    for p, occ in local.items():
        pair_counts[p] = pair_counts.get(p, 0) + occ * add_freq
        if word_is_new:
            s = pair_to_words.get(p)
            if s is None:
                pair_to_words[p] = {word}
            else:
                s.add(word)

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    *,
    num_processes: int | None = None
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Train a byte-level BPE tokenizer.

    Returns:
        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]    
    """
    if vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")
    if vocab_size < 256 + len(special_tokens):
        raise ValueError("vocab_size too small: must be >= 256 + len(special_tokens)")

    # ---- vocab init: 256 single-byte tokens + special tokens ----
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    next_id = 256
    for token in special_tokens:
        vocab[next_id] = token.encode("utf-8")
        next_id += 1
    
    # ---- pre-tokenization + counting (parallelization) ----
    if num_processes is None:
        num_processes = min(8, os.cpu_count() or 1)
    
    file_size = os.path.getsize(input_path)

    # # For small files, multiprocessing overhead dominates; use serial
    if num_processes <= 1 or file_size < 1_000_000:  # ~1MB
        word_freq = build_word_freq_serial(input_path, special_tokens)
    else:
        word_freq = build_word_freq_parallel(input_path, special_tokens, num_processes)
    
    if not word_freq:
        return vocab, []

    # ---- BPE merges ----
    pair_counts, pair_to_words = build_pair_stats(word_freq)
    merges: list[tuple[bytes, bytes]] = []
    while next_id < vocab_size:
        if not pair_counts:
            break
    
        # choose most frequent; tie-break by lexicographically largest pair
        (a, b), best_count = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
        if best_count <= 0:
            break
        
        new_token = a + b
        merges.append((a, b))
        vocab[next_id] = new_token
        next_id += 1

        affected = pair_to_words.get((a, b))
        if not affected:
            pair_counts.pop((a, b), None)
            continue

        # replace occurrences of (a,b) in every word
        add_back: dict[tuple[bytes, ...], int] = {}
        for word in list(affected):
            freq = word_freq.get(word)
            if freq is None:
                continue

            remove_word_contrib(word, freq, pair_counts, pair_to_words)
            del word_freq[word]

            new_word = apply_merge(word, a, b, new_token)
            add_back[new_word] = add_back.get(new_word, 0) + freq
        
        for new_word, add_freq in add_back.items():
            existed = new_word in word_freq
            word_freq[new_word] = word_freq.get(new_word, 0) + add_freq
            add_word_contrib(new_word, add_freq, pair_counts, pair_to_words, word_is_new=not existed)

    return vocab, merges

```

可以看到优化后的速度提升幅度大，测试时间从之前的 7.71s 降低到了现在的 0.84s，非常可观

在之前旧版（朴素版）中每一轮 merge 都需要做两件 “全量” 的事情

**A.全量重建pair_counts

```python
pair_counts = {}
for word, freq in word_freq.items():
    pair_counts[pair] += freq
```

每一轮都扫一遍 **所有 word** 的相邻 pair

**B.全量重建new_word_freq

```python
new_word_freq = {}
for word, freq in word_freq.items():
    new_word_freq[new_word] += freq
word_freq = new_word_freq
```

每一轮都要把 所有 word 都走一遍 “替换+拷贝”

所以旧版瓶颈的本质是：每次 merge 都对整个语料做一次全遍历

新版把全量重建变成只更新受影响的那部分

新版在进入 while 之前先做一次初始化：

pair_counts：全局 pair 的加权频次（只建一次）
pair_to_words：倒排索引（pair -> 哪些 word 含有这个 pair）
然后每一轮 merge：

1. 直接从 pair_counts 里选最大 pair (a, b)

2. 从 pair_to_words[(a,b)] 只拿到 受影响的 words（也就是包含该 pair 的那些 word）

3. 对这些受影响 words：
	把它们 “旧的 pair 贡献” 从全局统计里减掉（remove）
	把 word 合并成新 word

4. 把合并后的新 words 加回 word_freq，同时只把这些新 words 的 pair 贡献加回全局统计（add）

这里的关键就是：每轮只处理包含当前最佳 pair 的那些 word，其他完全不相关的 word 不动、不重扫

关于具体的代码实现，我们就简单看下 new_token 构建之后所做的事情（其他和朴素版实现基本一致）：

```python
affected = pair_to_words.get((a, b))
if not affected:
    pair_counts.pop((a, b), None)
    continue

```

首先通过 `new_token` 我们拿到语料库中受 `new_token` 影响的所有 words，也就是这里的 `affected` 变量。如果其为空则把 `pair_counts` 的 pair 给删掉，然后跳过这一轮，选下一个 pair；否则继续走后面的逻辑

```python
add_back: dict[tuple[bytes, ...], int] = {}
for word in list(affected):
    freq = word_freq.get(word)
    if freq is None:
        continue

    remove_word_contrib(word, freq, pair_counts, pair_to_words)
    del word_freq[word]

    new_word = apply_merge(word, a, b, new_token)
    add_back[new_word] = add_back.get(new_word, 0) + freq

```

第一段循环，把所有 affected 的旧 word 从语料中移除，并生成合并后的新 word

```python
def remove_word_contrib(
    word: tuple[bytes, ...],
    freq: int,
    pair_counts: dict[tuple[bytes, bytes], int],
    pair_to_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]],
) -> None:
    """
    Remove a word's contribution from pair_counts and pair_to_words.
    """
    local = pairs_in_word(word)
    for p, occ in local.items():
        s = pair_to_words.get(p)
        if s is not None:
            s.discard(word)
            if not s:
                del pair_to_words[p]
        
        new_c = pair_counts.get(p, 0) - occ * freq
        if new_c <= 0:
            pair_counts.pop(p, None)
        else:
            pair_counts[p] = new_c

```

`remove_word_contrib(...)` 函数用来从全局结构里撤销旧 word 的贡献，其内部逻辑主要是：

(A) 找出这个 word 的所有相邻 pair 以及出现次数（local）
(B) 对每个 pair，把 word 从倒排索引里移除
(C) 对每个 pair，把 word 的贡献从全局计数里减去，其中 occ 表示这个 pair 在该 word 内出现次数，freq 表示这个 word 在语料中出现次数

```python
def apply_merge(word: tuple[bytes, ...], a: bytes, b: bytes, new_token: bytes) -> tuple[bytes, ...]:
    """
    Replace occurrences of (a,b) with new_token.
    """
    if len(word) < 2:
        return word
    merged: list[bytes] = []
    i = 0
    L = len(word)
    while i < L:
        if i < L - 1 and word[i] == a and word[i + 1] ==b:
            merged.append(new_token)
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return tuple(merged)

del word_freq[word]

new_word = apply_merge(word, a, b, new_token)
add_back[new_word] = add_back.get(new_word, 0) + freq

```

接着通过 del 真正从语料库删除这个旧 word，并通过 `apply_merge` 函数生成合并后的新 word，最后用 `add_back` 收集所有变成 new_word 的旧 word 频次之和

```python
for new_word, add_freq in add_back.items():
    existed = new_word in word_freq
    word_freq[new_word] = word_freq.get(new_word, 0) + add_freq
    add_word_contrib(new_word, add_freq, pair_counts, pair_to_words, word_is_new=not existed)

```

第二段循环，把合并后的新 word 加回语料库，并把它们的贡献加入全局结构，`extsted` 主要用于倒排索引更新

```python
def add_word_contrib(
    word: tuple[bytes, ...],
    add_freq: int,
    pair_counts: dict[tuple[bytes, bytes], int],
    pair_to_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]],
    *,
    word_is_new: bool,
) -> None:
    """
    Add a word's contribution to pair_counts and pair_to_words.
    """
    if len(word) < 2:
        return
    local = pairs_in_word(word)
    for p, occ in local.items():
        pair_counts[p] = pair_counts.get(p, 0) + occ * add_freq
        if word_is_new:
            s = pair_to_words.get(p)
            if s is None:
                pair_to_words[p] = {word}
            else:
                s.add(word)

```

`add_word_contrib(...)` 函数用来把新 word 对全局统计的贡献加回去，刚好和 `remove_word_contrib` 做的事情相反：

- **(A) 计算新 word 的所有相邻 pair 及出现的次数**（`local`）
- **(B) 对每个 pair，把贡献加入全局计数**
- **(C) 如果** `word_is_new`**，把 new_word 加入倒排索引**

##  Problem (train_bpe_tinystories): BPE Training on TinyStories

## Problem (train_bpe_expts_owt): BPE Training on OpenWebText

##  Problem (tokenizer): Implementing the tokenizer
