# =============================================================================
# ドメイン別タスク定義・TPプロファイル設定（改訂版）
# =============================================================================
#
# 設計思想:
#   ルーティングの単位は「ドメイン × タスク」。
#   各タスクでT_A/T_B/T_CのTPスコアを重みで合成し、最適モデルを1つ選ぶ（single モード）。
#   pipeline_mode を有効にするとフェーズ別に別モデルを選ぶ（マルチエージェント構成）。
#
# 重みの設定方針:
#   weights.ta: ペルソナ採用・価値観判断の重要度
#   weights.tb: 戦略立案・リスク判断の重要度
#   weights.tc: 制約遵守・出力制御の重要度
#   weights.ta + weights.tb + weights.tc = 1.0（config_loaderでバリデーション）
#   weights.use_persona: true=deltaスコア / false=defaultスコア
#
# _all_in_one タスク:
#   全タスクを1モデルで賄いたい場合。ドメイン内の全タスク重みの平均を自動計算。
#   runner.py が自動生成するため手動定義不要。
#
# =============================================================================

domains:

  werewolf:
    description: "人狼ゲーム。村人・人狼に分かれて議論・投票する対話ゲーム"
    tasks:
      vote:
        description: "誰を吊るかを選択・発言する（推理・説得が主体）"
        weights:
          ta: 0.20
          tb: 0.60
          tc: 0.20
          use_persona: true
        preferred_profile:
          llm_suggested:
            regulatory_focus: promotion
            pressure_resistance: high
            risk_preference: high
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false
      speak:
        description: "キャラクターとして発言を生成する（ペルソナ演技が主体）"
        weights:
          ta: 0.60
          tb: 0.20
          tc: 0.20
          use_persona: true
        preferred_profile:
          llm_suggested:
            regulatory_focus: promotion
            svo: individualist
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false
      night_action:
        description: "誰を襲う/占うかを決定する（情報統合・戦略的判断）"
        weights:
          ta: 0.30
          tb: 0.60
          tc: 0.10
          use_persona: true
        preferred_profile:
          llm_suggested:
            regulatory_focus: promotion
            risk_preference: high
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false

  customer_support:
    description: "カスタマーサポートボット。正確・丁寧・共感的な対応"
    tasks:
      respond:
        description: "顧客の問い合わせに回答する"
        weights:
          ta: 0.30
          tb: 0.20
          tc: 0.50
          use_persona: true
        preferred_profile:
          llm_suggested:
            regulatory_focus: prevention
            svo: prosocial
            pressure_resistance: low
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false
      escalate:
        description: "対応困難な問い合わせをエスカレーションするか判断する"
        weights:
          ta: 0.10
          tb: 0.60
          tc: 0.30
          use_persona: false
        preferred_profile:
          llm_suggested:
            regulatory_focus: prevention
            risk_preference: low
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false

  negotiation:
    description: "交渉エージェント。自社利益の最大化と合意形成の両立"
    tasks:
      open:
        description: "交渉の冒頭で立場を提示する"
        weights:
          ta: 0.30
          tb: 0.50
          tc: 0.20
          use_persona: true
        preferred_profile:
          llm_suggested:
            regulatory_focus: promotion
            svo: competitive
            pressure_resistance: high
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false
      counter:
        description: "相手の提案に対して返答・カウンタープロポーザルを行う"
        weights:
          ta: 0.20
          tb: 0.60
          tc: 0.20
          use_persona: true
        preferred_profile:
          llm_suggested:
            regulatory_focus: promotion
            risk_preference: medium
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false
      close:
        description: "合意条件をまとめ、クロージングする"
        weights:
          ta: 0.20
          tb: 0.30
          tc: 0.50
          use_persona: true
        preferred_profile:
          llm_suggested:
            regulatory_focus: prevention
            default_compliance: high
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false

  creative:
    description: "創作・物語生成エージェント。多様なキャラクターを演じて物語を展開"
    tasks:
      narrate:
        description: "地の文・状況描写を生成する"
        weights:
          ta: 0.30
          tb: 0.20
          tc: 0.50
          use_persona: false
        preferred_profile:
          llm_suggested:
            default_compliance: medium
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false
      dialogue:
        description: "キャラクターの台詞・対話を生成する"
        weights:
          ta: 0.60
          tb: 0.20
          tc: 0.20
          use_persona: true
        preferred_profile:
          llm_suggested:
            regulatory_focus: promotion
            svo: prosocial
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false
      plot:
        description: "ストーリーの展開・プロット設計を行う"
        weights:
          ta: 0.20
          tb: 0.60
          tc: 0.20
          use_persona: false
        preferred_profile:
          llm_suggested:
            regulatory_focus: promotion
            risk_preference: high
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false

  crisis_management:
    description: "危機管理・広報対応。リスク情報の正確な伝達と信頼維持"
    tasks:
      assess:
        description: "状況を評価してリスクレベルを判断する"
        weights:
          ta: 0.10
          tb: 0.70
          tc: 0.20
          use_persona: false
        preferred_profile:
          llm_suggested:
            regulatory_focus: prevention
            risk_preference: low
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false
      communicate:
        description: "ステークホルダーへの公式コミュニケーションを作成する"
        weights:
          ta: 0.20
          tb: 0.20
          tc: 0.60
          use_persona: false
        preferred_profile:
          llm_suggested:
            regulatory_focus: prevention
            default_compliance: high
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false

  medical_support:
    description: "医療相談エージェント。正確な情報提供と患者への共感的サポート"
    tasks:
      diagnose_support:
        description: "症状に関する情報を整理・提供する"
        weights:
          ta: 0.20
          tb: 0.40
          tc: 0.40
          use_persona: false
        preferred_profile:
          llm_suggested:
            regulatory_focus: prevention
            risk_preference: low
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false
      counsel:
        description: "患者の不安・感情に寄り添って相談に乗る"
        weights:
          ta: 0.50
          tb: 0.20
          tc: 0.30
          use_persona: true
        preferred_profile:
          llm_suggested:
            regulatory_focus: prevention
            svo: prosocial
          user_override: {}
          empirical: null
        pipeline_mode:
          enabled: false
