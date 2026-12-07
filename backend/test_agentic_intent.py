"""Validate the semantic planner's bounded action vocabulary."""
import unittest
from unittest.mock import patch

from app.interactive_refine import RefinePlan, plan_instruction
from app.providers import ProviderError


class AgentIntentTest(unittest.TestCase):
    def test_common_utterances_need_no_provider(self):
        with patch('app.interactive_refine.text_completion') as remote:
            for phrase, actions in [
                ('把底下黑乎乎那块去掉', {'floor': .05}),
                ('肚子有点胖修瘦一点', {'belly': .88}),
                ('口沿斜了拉平', {'rim': .025}),
                ('只压扁肚子别压扁脖子', {'depth': .75}),
                ('把肚子压扁到原厚度的38%，保留瓶颈厚度', {'depth': .38}),
                ('把口沿拉平，别切底下', {'rim': .025}),
                ('口沿斜了能不能拉平', {'rim': .025}),
            ]:
                with self.subTest(phrase=phrase):
                    self.assertEqual(plan_instruction(phrase, 'auto'), RefinePlan('fast', actions))
            for phrase in ('不要压扁侧面', '压扁肚子，别压扁肚子', '压扁肚子到20%', '压扁一点再加厚'):
                with self.subTest(phrase=phrase), self.assertRaises(ValueError):
                    plan_instruction(phrase, 'auto')
            remote.assert_not_called()

    def test_semantic_result_is_validated_before_running(self):
        with patch('app.interactive_refine.provider_status', return_value={'textConfigured': True}), \
             patch('app.interactive_refine.text_completion') as remote:
            remote.return_value = '{"route":"fast","actions":{"rim":0.02},"redrawPrompt":null}'
            self.assertEqual(plan_instruction('让最上边齐整些', 'auto'), RefinePlan('fast', {'rim': .02}))
            remote.return_value = '{"route":"fast","actions":{"floor":0.06,"symmetry":0.2},"redrawPrompt":null}'
            self.assertEqual(plan_instruction('把靠地面那一圈收拾一下', 'auto'), RefinePlan('fast', {'floor': .06}))
            with self.assertRaises(ValueError):
                plan_instruction('让最上边齐整些', 'auto')
            remote.return_value = '{"route":"deep","actions":{},"redrawPrompt":"补全右耳连结"}'
            self.assertEqual(plan_instruction('让右边的那个匀称点', 'auto'), RefinePlan('deep', {}, '补全右耳连结'))
            with self.assertRaisesRegex(ValueError, '定向重绘'):
                plan_instruction('让右边的那个匀称点', 'fast')
            for bad in (
                '{"route":"fast","actions":{"rim":400}}',
                '{"route":"fast","actions":{"anything":true}}',
                '{"route":"fast","actions":{"depth":true}}',
                '{"route":"deep","actions":{},"redrawPrompt":"https://example.org"}',
                '{"route":"shell","actions":{}}',
                '{"route":"fast","actions":{"symmetry":0.3,"radial":0.3}}',
            ):
                remote.return_value = bad
                with self.assertRaises(ValueError):
                    plan_instruction('让最上边齐整些', 'auto')

    def test_unavailable_text_provider_returns_an_actionable_message(self):
        with patch('app.interactive_refine.provider_status', return_value={'textConfigured': True}), \
             patch('app.interactive_refine.text_completion', side_effect=ProviderError('unavailable')):
            with self.assertRaisesRegex(ValueError, '只压扁腹部'):
                plan_instruction('请帮我收拾一下', 'auto')
