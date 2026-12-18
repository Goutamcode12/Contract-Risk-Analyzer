# OOD labeling guide

Label every row of each `*.labels.csv` sheet in `data/ood/labels/`.

## Rules (these keep the result honest)

1. **Label blind.** Do not run ContractGuard on a contract before you have
   finished labeling it. The sheet deliberately contains no model output.
2. In the `labels` column write **every** clause type that applies, using the
   exact names below, separated by `;` (e.g. `Governing Law; Insurance`).
3. If a clause is none of these types, write `None`. **Never leave a
   cell blank** - blank rows are rejected, not counted as correct.
4. Do not edit the `clause_id` or `text` columns and do not delete rows.
5. Follow the CUAD definition: a clause gets a type if it contains text a
   lawyer would highlight for that category, even if only part of the clause.

## The 41 clause types (official CUAD definitions)

| Clause type | Definition |
|---|---|
| Affiliate License-Licensee | Does the contract contain a license grant to a licensee (incl. sublicensor) and the affiliates of such licensee/sublicensor? |
| Affiliate License-Licensor | Does the contract contain a license grant by affiliates of the licensor or that includes intellectual property of affiliates of the licensor? |
| Agreement Date | The date of the contract |
| Anti-Assignment | Is consent or notice required of a party if the contract is assigned to a third party? |
| Audit Rights | Does a party have the right to audit the books, records, or physical locations of the counterparty to ensure compliance with the contract? |
| Cap On Liability | Does the contract include a cap on liability upon the breach of a party’s obligation? This includes time limitation for the counterparty to bring claims or maximum amount for recovery. |
| Change Of Control | Does one party have the right to terminate or is consent or notice required of the counterparty if such party undergoes a change of control, such as a merger, stock sale, transfer of all or substantially all of its assets or business, or assignment by operation of law? |
| Competitive Restriction Exception | This category includes the exceptions or carveouts to Non-Compete, Exclusivity and No-Solicit of Customers above. |
| Covenant Not To Sue | Is a party restricted from contesting the validity of the counterparty’s ownership of intellectual property or otherwise bringing a claim against the counterparty for matters unrelated to the contract? |
| Document Name | The name of the contract |
| Effective Date | The date when the contract is effective |
| Exclusivity | Is there an exclusive dealing commitment with the counterparty? This includes a commitment to procure all “requirements” from one party of certain technology, goods, or services or a prohibition on licensing or selling technology, goods or services to third parties, or a prohibition on collaborating or working with other parties), whether during the contract or after the contract ends (or both). |
| Expiration Date | On what date will the contract's initial term expire? |
| Governing Law | Which state/country's law governs the interpretation of the contract? |
| Insurance | Is there a requirement for insurance that must be maintained by one party for the benefit of the counterparty? |
| Ip Ownership Assignment | Does intellectual property created by one party become the property of the counterparty, either per the terms of the contract or upon the occurrence of certain events? |
| Irrevocable Or Perpetual License | Does the contract contain a license grant that is irrevocable or perpetual? |
| Joint Ip Ownership | Is there any clause providing for joint or shared ownership of intellectual property between the parties to the contract? |
| License Grant | Does the contract contain a license granted by one party to its counterparty? |
| Liquidated Damages | Does the contract contain a clause that would award either party liquidated damages for breach or a fee upon the termination of a contract (termination fee)? |
| Minimum Commitment | Is there a minimum order size or minimum amount or units per-time period that one party must buy from the counterparty under the contract? |
| Most Favored Nation | Is there a clause that if a third party gets better terms on the licensing or sale of technology/goods/services described in the contract, the buyer of such technology/goods/services under the contract shall be entitled to those better terms? |
| No-Solicit Of Customers | Is a party restricted from contracting or soliciting customers or partners of the counterparty, whether during the contract or after the contract ends (or both)? |
| No-Solicit Of Employees | Is there a restriction on a party’s soliciting or hiring employees and/or contractors from the counterparty, whether during the contract or after the contract ends (or both)? |
| Non-Compete | Is there a restriction on the ability of a party to compete with the counterparty or operate in a certain geography or business or technology sector? |
| Non-Disparagement | Is there a requirement on a party not to disparage the counterparty? |
| Non-Transferable License | Does the contract limit the ability of a party to transfer the license being granted to a third party? |
| Notice Period To Terminate Renewal | What is the notice period required to terminate renewal? |
| Parties | The two or more parties who signed the contract |
| Post-Termination Services | Is a party subject to obligations after the termination or expiration of a contract, including any post-termination transition, payment, transfer of IP, wind-down, last-buy, or similar commitments? |
| Price Restrictions | Is there a restriction on the ability of a party to raise or reduce prices of technology, goods, or services provided? |
| Renewal Term | What is the renewal term after the initial term expires? This includes automatic extensions and unilateral extensions with prior notice. |
| Revenue/Profit Sharing | Is one party required to share revenue or profit with the counterparty for any technology, goods, or services? |
| Rofr/Rofo/Rofn | Is there a clause granting one party a right of first refusal, right of first offer or right of first negotiation to purchase, license, market, or distribute equity interest, technology, assets, products or services? |
| Source Code Escrow | Is one party required to deposit its source code into escrow with a third party, which can be released to the counterparty upon the occurrence of certain events (bankruptcy, insolvency, etc.)? |
| Termination For Convenience | Can a party terminate this contract without cause (solely by giving a notice and allowing a waiting period to expire)? |
| Third Party Beneficiary | Is there a non-contracting party who is a beneficiary to some or all of the clauses in the contract and therefore can enforce its rights against a contracting party? |
| Uncapped Liability | Is a party’s liability uncapped upon the breach of its obligation in the contract? This also includes uncap liability for a particular type of breach such as IP infringement or breach of confidentiality obligation. |
| Unlimited/All-You-Can-Eat-License | Is there a clause granting one party an “enterprise,” “all you can eat” or unlimited usage license? |
| Volume Restriction | Is there a fee increase or consent requirement, etc. if one party’s use of the product/services exceeds certain threshold? |
| Warranty Duration | What is the duration of any warranty against defects or errors in technology, products, or services provided under the contract? |
