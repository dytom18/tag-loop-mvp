from io import BytesIO
import unittest

from openpyxl import Workbook
from src.table_import import prepare_import


class FieldInventoryTests(unittest.TestCase):
    def preview(self, contents, **options):
        return prepare_import(contents.encode(), 'dictionary.csv',
                              defaults=options.pop('defaults', {'inventory_round':'第一期'}), **options)

    def test_field_names_and_comments_produce_stable_asset_identifiers(self):
        header = 'table_schema,table_name,column_name,column_comment\n'
        lines = ['crm,user_info,phone,', 'crm,orders,orderAmount,', 'crm,user_info,email,回访专用邮箱']
        preview, rows = self.preview(header + '\n'.join(lines))
        self.assertTrue(preview['can_import'], preview['errors'])
        self.assertEqual([r['external_id'] for r in rows], ['crm.user_info.phone','crm.orders.orderAmount','crm.user_info.email'])
        self.assertIn('手机号', rows[0]['text'])
        self.assertIn('订单金额', rows[1]['text'])
        self.assertEqual(rows[2]['text'], '回访专用邮箱')
        self.assertEqual(rows[0]['asset_context']['asset_path'],'crm.user_info.phone')
        self.assertFalse(rows[0]['asset_context']['category'])
        self.assertEqual(preview['inventory']['missing_counts']['category'],3)
        _, reordered = self.preview(header + '\n'.join(reversed(lines)))
        self.assertEqual(reordered, rows[::-1])

    def test_excel_group_defaults_only_fill_blank_fields_in_the_right_database(self):
        wb = Workbook()
        ws = wb.active
        ws.append(['字段清单'])
        ws.append(['数据库名','表名','字段名','字段注释','责任部门','资产编号','资产路径'])
        ws.append(['销售','客户表','手机号码',None,'专属部门','X-1','自定义路径'])
        ws.append(['销售','客户表','id','客户编号'])
        ws.append(['售后','客户表','email','联系邮箱'])
        output = BytesIO()
        wb.save(output)
        defaults = {'owner':'整批部门','inventory_round':'第一期'}
        first,_ = prepare_import(output.getvalue(),'原表.xlsx', defaults=defaults)
        self.assertEqual(first['header_row'],2)
        groups = first['inventory']['groups']
        self.assertEqual([g['count'] for g in groups],[2,1])
        preview, rows = prepare_import(output.getvalue(),'原表.xlsx', defaults=defaults,
            mapping=first['mapping'], table_defaults={groups[0]['key']:{'owner':'销售部','sharing':'内部','purpose':'售后回访'}})
        self.assertTrue(preview['can_import'],preview['errors'])
        self.assertEqual([r['asset_context']['owner'] for r in rows],['专属部门','销售部','整批部门'])
        self.assertEqual([r['asset_context']['purpose'] for r in rows],['售后回访','售后回访',''])
        self.assertEqual(rows[0]['external_id'],'X-1')
        self.assertEqual(rows[0]['asset_context']['asset_path'],'自定义路径')
        self.assertEqual(preview['inventory']['missing_counts'].get('owner',0),0)
        self.assertEqual(preview['inventory']['missing_counts']['sharing'],1)

    def test_unknown_names_beyond_ten_and_description_edits(self):
        text = '表名,字段名,字段注释\n' + ''.join(f't,col{i},列{i}\n' for i in range(11)) + 't,x17,\nt,phone,\n'
        first, _ = self.preview(text)
        self.assertFalse(first['can_import'])
        self.assertEqual([e['row'] for e in first['inventory']['entries'] if e['origin']=='unknown'],[13])
        checked, rows = self.preview(text,descriptions={'13':'积分余额','14':'客户电话'})
        self.assertTrue(checked['can_import'], checked['errors'])
        self.assertEqual([r['text'] for r in rows[-2:]],['积分余额','客户电话'])
        with self.assertRaises(ValueError):
            self.preview(text, descriptions={'2':'替换已有注释'})

    def test_invalid_keys_duplicate_names_and_missing_columns_are_rejected(self):
        text = '表名,字段名\nusers,phone\nusers,phone\n,phone\nusers,\n'
        preview,_ = self.preview(text)
        self.assertFalse(preview['can_import'])
        self.assertEqual({e['row'] for e in preview['errors']},{2,3,4,5})
        for invalid in ({'table_defaults':{'bad':{'owner':'x'}}},{'descriptions':{'999':'x'}},
                        {'table_defaults':{'bad':{'label':'L1'}}},{'descriptions':{'2':3}}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.preview(text,**invalid)

    def test_unknown_not_guessed_and_raw_samples_not_exposed(self):
        text='表名,字段名,授权扫描样本\norders,phoneHashXYZ,hidden@example.com\n'
        preview, _ = self.preview(text)
        self.assertFalse(preview['can_import'])
        self.assertNotIn('hidden@example.com', str(preview))
        self.assertEqual(preview['inventory']['entries'][0]['origin'],'unknown')
        with self.assertRaises(ValueError):
            self.preview(text,mapping={'column_comment':2})

    def test_regular_inventory_is_not_reinterpreted(self):
        preview, rows=self.preview('编号,数据描述,表名\nX1,客户资料,user_info\n')
        self.assertTrue(preview['can_import'])
        self.assertFalse(preview.get('inventory'))
        self.assertEqual(rows[0]['external_id'],'X1')

    def test_adding_a_batch_source_preserves_edits_and_does_not_merge_groups(self):
        contents = '来源,表名,字段名\n,users,phone\nprod,users,email\n'
        before,_ = self.preview(contents)
        first = before['inventory']['groups'][0]['key']
        preview,rows = self.preview(contents,defaults={'source':'prod','inventory_round':'Q1'},
                                   table_defaults={first:{'owner':'甲'}})
        self.assertTrue(preview['can_import'])
        self.assertEqual(rows[0]['asset_context']['owner'],'甲')
        self.assertEqual(rows[1]['asset_context']['owner'],'')
        self.assertEqual(rows[0]['external_id'],'prod/users.phone')

    def test_qualified_names_cannot_collide_with_literal_dots_or_another_schema(self):
        text='数据库,模式名,表名,字段名\na,,t,email\n,a,t,email\n,,a.t,email\n'
        preview,rows=self.preview(text)
        self.assertTrue(preview['can_import'])
        self.assertEqual(len(preview['inventory']['groups']),3)
        self.assertEqual(len({r['external_id'] for r in rows}),3)

    def test_bad_source_data_cannot_be_repaired_by_overwriting_a_formula(self):
        wb=Workbook()
        wb.active.append(['表名','字段名','字段说明'])
        wb.active.append(['users','phone','=1+1'])
        buf=BytesIO()
        wb.save(buf)
        preview,rows=prepare_import(buf.getvalue(),'bad.xlsx',defaults={'inventory_round':'Q1'})
        self.assertFalse(preview['can_import'])
        self.assertEqual(rows,[])
        self.assertEqual(preview['errors'][0]['field'],'column_comment')

    def test_too_long_identity_and_multiple_column_candidates_block_import(self):
        preview,_=self.preview('表名,字段名\nt,'+'a'*501+'\n')
        self.assertFalse(preview['can_import'])
        self.assertIn('column_name',{e['field'] for e in preview['errors']})
        text='表名,字段名,列名,字段注释\na,foo,bar,记录日期\n'
        first,_=self.preview(text)
        self.assertFalse(first['can_import'])
        self.assertIn('column_name',{e['field'] for e in first['errors']})
        _,rows=self.preview(text,mapping={'column_name':2})
        self.assertEqual(rows[0]['external_id'],'a.bar')
