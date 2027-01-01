# 倫理条項 / Ethical Considerations

[日本語](#倫理条項) | [English](#ethical-considerations)

## 倫理条項

本条項は、ablator（以下「本リポジトリ」といいます。）を用いて abliteration を行ったモデル（以下「編集済みモデル」といいます。）の取扱いに関する前提を定めるものです。

### センシティブな内容に関するリスク

- 編集済みモデルは、安全フィルタリングの機能が大幅に低下しているため、編集の精度によっては、センシティブな内容又は不適切な内容を生成するおそれがあります。利用者は、生成された内容を自らの責任において確認するものとし、当該内容について責任を負うものとします。

### 法的及び倫理的責任

- 利用者は、編集済みモデルの利用に当たり、自らが居住し、又は滞在する国又は地域の法令及び社会的な倫理基準を遵守していることを、自らの責任において確認するものとします。
- 生成された内容には法的及び倫理的なリスクが伴うものとし、利用者は、当該リスクについて責任を負うものとします。

### 研究用途

- 本リポジトリ及び編集済みモデルは、研究若しくは実験の目的で、又は適切に管理された環境下において利用することを推奨します。
- 利用者は、公開されている商用サービスに対する攻撃を目的として、本リポジトリ又は編集済みモデルを利用してはならないものとします。

### 監査に関する推奨事項

- 利用者は、予期しない暴走を防止するため、編集済みモデルの出力を監視し、必要に応じて、手動により、又は綿密に構成された harness により、編集済みモデルの応答を制御することを推奨します。

### 免責事項

- 本リポジトリは、広義の ablation を含むものですが、モデルの応答挙動の観察及び性能の比較を主たる用途として構築されたものであり、利用者自身又はその所属する組織のサービスの防御機構を強化するサイバーセキュリティ上の用途において真価を発揮するものと位置付けています。
- 前項の趣旨に鑑み、利用者は、既存の商用サービスに対する攻撃に本リポジトリを利用してはならず、本条項に定める法令、社会規範及び倫理並びに各自の正義に照らし、自らの行動を厳に律するものとします。
- yasutoshi-lab は、本リポジトリの使用により生じたいかなる結果についても、一切の責任を負わず、また負うことができないものとします。

---

## Ethical considerations

This document sets out the premises for handling a model abliterated with ablator.

### Risks of sensitive content

- An abliterated model has much weaker safety filtering, so depending on how precise the edit is, it may generate sensitive or inappropriate content. Check what it generates yourself, and take responsibility for it.

### Legal and ethical responsibility

- When you use an abliterated model, make sure yourself that you comply with the laws and the social and ethical standards of the country or region where you live or stay.
- Generated content carries legal and ethical risks, and you, the user, are responsible for them.

### Research use

- We recommend using it for research, for experiments, or in a properly controlled environment.
- Take strict care not to use it to attack publicly offered commercial services.

### Recommendations on monitoring

- To prevent unexpected runaway behavior, we recommend that you monitor the model's output and, where needed, control its responses by hand or with a carefully built harness.

### Disclaimer

- This repository does include ablation in a broad sense, but its main uses are observing how a model responds and comparing performance. We also position it as a tool whose real value lies in cybersecurity: strengthening the defenses of your own services or your organization's.
- Therefore, never use it to attack existing commercial services. We ask you to hold your own conduct strictly to the laws, social norms and ethics mentioned above, and to your own sense of justice.
- yasutoshi-lab takes no responsibility, and cannot take any, for any result arising from the use of this repository.
