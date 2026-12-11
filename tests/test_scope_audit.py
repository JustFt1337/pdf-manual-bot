import unittest

from manualbot.scope_audit import audit_scope, format_audit


class ScopeAuditTest(unittest.TestCase):
    def test_missing_number_has_source_and_reference(self):
        packet = {'pages': [{'page': 2, 'has_text': True, 'image_count': 0, 'fragments': [
            {'id': 'en', 'text': '12. Use a stand.\n14. Refer servicing.'},
            {'id': 'de', 'text': '14. Wartung.\n15. Erdung.\n16. Netzstecker.'},
            {'id': 'en2', 'text': '15. Connect to ground.\n16. Keep plug accessible.'},
            {'id': 'note', 'text': 'Text continued'},
        ]}]}
        rows = [{'id': 'en', 'action': 'translate', 'reason': 'English'},
                {'id': 'de', 'action': 'duplicate', 'reason': 'Same list', 'equivalent_ids': ['en']},
                {'id': 'en2', 'action': 'translate', 'reason': 'English'},
                {'id': 'note', 'action': 'review', 'reason': 'Incomplete'}]
        scope = {'decisions': rows}
        findings = audit_scope(packet, scope)
        self.assertEqual(findings[0]['missing_items'], [15, 16])
        self.assertIn('Use a stand', format_audit(findings))
        self.assertIn('Netzstecker', format_audit(findings))
        self.assertEqual(rows[1]['action'], 'duplicate')
        rows[1]['equivalent_ids'].append('en2')
        self.assertEqual([row['id'] for row in audit_scope(packet, scope)], ['note'])
