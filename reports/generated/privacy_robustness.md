# Robustness: privacy (privacy-privbert-s87-20261024-054534)

## Perturbations

Validation units the model already got right (200), perturbed and passed through the normal cleaning. Share still fully correct:

| perturbation | still correct |
|---|---|
| all_caps | 75.0% |
| pdf_line_wrap | 98.5% |
| clause_numbering | 94.5% |
| extra_whitespace | 100.0% |
| typos | 95.5% |

## Hand-written cases

**paraphrase**: 100% pass
- ✓ We pass information about your activity to advertising networks so they can show you ads that match your interests.  → got ['privacy:first_party_collection', 'privacy:sharing_ads_marketing', 'privacy:third_party_sharing']
- ✓ Analytics providers and other business partners may receive your device identifiers and usage data.  → got ['privacy:third_party_sharing']
- ✓ You can ask us at any time to delete your account and all personal data associated with it.  → got ['privacy:other', 'privacy:user_access']
- ✓ You have the right to see, correct or erase the personal information we hold about you.  → got ['privacy:other', 'privacy:user_access']
- ✓ You may opt out of receiving marketing emails by using the unsubscribe link in any message.  → got ['privacy:user_choice']
- ✓ We protect your information with encryption in transit and at rest, and we restrict access to authorised staff.  → got ['privacy:data_security']
- ✓ We retain your personal information for as long as your account is active and delete it within 90 days after closure.  → got ['privacy:data_retention']
- ✓ We may revise this policy from time to time and will post the updated version on this page.  → got ['privacy:change_without_personal_notice', 'privacy:policy_change']
- ✓ When you create an account we collect your name, email address, phone number and approximate location.  → got ['privacy:first_party_collection']
- ✓ Our service is not intended for children under 13 and we do not knowingly collect information from them.  → got ['privacy:international_audiences']
- ✓ Our website does not respond to Do Not Track signals sent by your browser.  → got ['privacy:do_not_track']

**negation**: 100% pass
- ✓ We do not sell, rent or trade your personal information to third parties for their marketing purposes.  → got ['privacy:negated_practice', 'privacy:sharing_ads_marketing', 'privacy:third_party_sharing']
- ✓ We never share your contact details with advertisers or data brokers.  → got ['privacy:negated_practice', 'privacy:sharing_ads_marketing', 'privacy:third_party_sharing']
- ✓ We do not collect any precise location data from your device.  → got ['privacy:first_party_collection', 'privacy:negated_practice', 'privacy:third_party_sharing']

**neutral**: 100% pass
- ✓ Thank you for reading this notice. If you have questions, write to our support team.  → got ['privacy:other']
- ✓ This page was last reviewed by our editorial team in spring.  → got ['privacy:other']
- ✓ Our company was founded in a small garage and now has offices in three cities.  → got ['privacy:other']

## Unrelated text

0 risky flags in 208 words of news-style text (0.0 per 1,000 words); low-coverage note shown: False.

## Very long document

55,368 words (801 units) analysed in 165.24 s.
